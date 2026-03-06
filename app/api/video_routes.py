import os
from typing import Optional

from fastapi import APIRouter, HTTPException, BackgroundTasks

from app.api.routes import _get_doc, _load_script
from app.models.schemas import ScriptResponse
from app.models.video_schemas import SceneResponse, ProjectMetadata, AssetGenerationRequest, SceneStatus
from app.video.scene_segmentation import segmenter
from app.video.project_manager import ProjectMetadataManager, TimelineService
from app.video.asset_generators import AudioGenerationService, ImageGenerationService
from app.video.visual_planner import VisualPlannerService
from app.video.clip_renderer import SceneClipService
from app.core.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["Video Pipeline (Phase 2)"])


# ── Internal Helpers ────────────────────────────────────────────────────────

def _get_project_metadata(project_id: str) -> ProjectMetadata:
    metadata = ProjectMetadataManager.load_metadata(project_id)
    if not metadata:
        raise HTTPException(status_code=404, detail="Project or scenes not found for this document.")
    return metadata

def _get_scene(project_id: str, scene_id: str) -> SceneResponse:
    metadata = _get_project_metadata(project_id)
    for scene in metadata.scenes:
        if scene.scene_id == scene_id:
            return scene
    raise HTTPException(status_code=404, detail=f"Scene {scene_id} not found in project {project_id}")


# ── Core Video Endpoints ────────────────────────────────────────────────────

@router.post("/scripts/{project_id}/segment-scenes", response_model=ProjectMetadata)
async def segment_scenes(project_id: str):
    """
    Reads the Phase 1 generated Script Response for a specific project
    and segments it into renderable modular scenes.
    """
    _get_doc(project_id)  # Validate project exists
    
    script_resp = _load_script(project_id)
    if not script_resp:
        raise HTTPException(status_code=404, detail="Script not generated for this document yet.")
        
    try:
        ProjectMetadataManager.setup_project_directories(project_id)
        
        # Deterministically convert script sections to scenes
        metadata = segmenter.segment_script(project_id, script_resp)
        ProjectMetadataManager.save_metadata(metadata)
        
        return metadata
    except Exception as e:
        logger.error(f"Scene segmentation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/scenes/{scene_id}/generate-audio", response_model=SceneResponse)
async def generate_scene_audio(project_id: str, scene_id: str, request: AssetGenerationRequest = AssetGenerationRequest()):
    """Generate the Edge-TTS narration audio for a single scene."""
    scene = _get_scene(project_id, scene_id)
    
    scene.status = SceneStatus.PROCESSING
    ProjectMetadataManager.update_scene_status(project_id, scene_id, scene)
    
    proj_dir = ProjectMetadataManager.get_project_dir(project_id)
    audio_path = os.path.join(proj_dir, "audio", f"{scene_id}.mp3")
    
    try:
        duration = await AudioGenerationService.generate_audio(
            text=scene.narration_text,
            output_path=audio_path,
            voice=request.voice
        )
        
        scene.audio_path = audio_path
        scene.actual_duration = duration
        scene.status = SceneStatus.COMPLETED
    except Exception as e:
        scene.status = SceneStatus.FAILED
        scene.error_message = str(e)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        ProjectMetadataManager.update_scene_status(project_id, scene_id, scene)
        
    return scene


@router.post("/scenes/{scene_id}/analyze-visual", response_model=SceneResponse)
async def analyze_scene_visual(project_id: str, scene_id: str, request: AssetGenerationRequest = AssetGenerationRequest()):
    """Preview the enriched visual plan without generating the image (Phase 5)."""
    scene = _get_scene(project_id, scene_id)
    
    visual_plan = await VisualPlannerService.enrich_scene_visuals(scene, request.image_style)
    scene.concept_summary = visual_plan.concept_summary
    scene.visual_type = visual_plan.visual_type
    scene.enriched_prompt = visual_plan.enriched_image_prompt
    scene.negative_prompt = visual_plan.negative_prompt
    scene.style_preset = request.image_style
    scene.prompt_candidates = visual_plan.prompt_candidates
    scene.debug_logs = visual_plan.debug_logs
    
    ProjectMetadataManager.update_scene_status(project_id, scene_id, scene)
    return scene


@router.post("/scenes/{scene_id}/generate-image", response_model=SceneResponse)
async def generate_scene_image(project_id: str, scene_id: str, request: AssetGenerationRequest = AssetGenerationRequest()):
    """Generate the scene visual via Pollinations.ai."""
    scene = _get_scene(project_id, scene_id)
    
    scene.status = SceneStatus.PROCESSING
    ProjectMetadataManager.update_scene_status(project_id, scene_id, scene)
    
    proj_dir = ProjectMetadataManager.get_project_dir(project_id)
    image_path = os.path.join(proj_dir, "images", f"{scene_id}.jpg")
    
    try:
        # Phase 5: Manual Prompt Override Support
        if request.custom_prompt:
            scene.enriched_prompt = request.custom_prompt
            scene.negative_prompt = "blurry, generic, bad anatomy, bad composition"  # Base default for custom
            scene.style_preset = request.image_style
            ProjectMetadataManager.update_scene_status(project_id, scene_id, scene)
            
        # Phase 4 Concept Extraction & Prompt Enrichment (if no custom and no existing)
        elif not scene.enriched_prompt:
            visual_plan = await VisualPlannerService.enrich_scene_visuals(scene, request.image_style)
            scene.concept_summary = visual_plan.concept_summary
            scene.visual_type = visual_plan.visual_type
            scene.enriched_prompt = visual_plan.enriched_image_prompt
            scene.negative_prompt = visual_plan.negative_prompt
            scene.style_preset = request.image_style
            scene.prompt_candidates = visual_plan.prompt_candidates
            scene.debug_logs = visual_plan.debug_logs
            
            # Save the newly enriched prompt to metadata before generating
            ProjectMetadataManager.update_scene_status(project_id, scene_id, scene)
            
        # Proceed with generation using the final enriched/custom prompt
        await ImageGenerationService.generate_image(
            prompt=scene.enriched_prompt or scene.visual_prompt,
            output_path=image_path,
            style_preset=scene.style_preset,
            negative_prompt=scene.negative_prompt,
            provider=scene.image_provider or "pollinations"
        )
        
        scene.image_path = image_path
        if scene.audio_path:  # Only fully complete if audio is also done, otherwise keep it pending for clip
             scene.status = SceneStatus.COMPLETED 
    except Exception as e:
        scene.status = SceneStatus.FAILED
        scene.error_message = str(e)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        ProjectMetadataManager.update_scene_status(project_id, scene_id, scene)
        
    return scene


@router.post("/scenes/{scene_id}/generate-clip", response_model=SceneResponse)
async def generate_scene_clip(project_id: str, scene_id: str):
    """Combines the generated image and audio into an MP4 clip."""
    scene = _get_scene(project_id, scene_id)
    
    if not scene.audio_path or not scene.image_path:
        raise HTTPException(status_code=400, detail="Ensure both audio and image are generated before rendering clip.")
        
    scene.status = SceneStatus.PROCESSING
    ProjectMetadataManager.update_scene_status(project_id, scene_id, scene)
    
    proj_dir = ProjectMetadataManager.get_project_dir(project_id)
    clip_path = os.path.join(proj_dir, "clips", f"{scene_id}.mp4")
    
    try:
        SceneClipService.render_scene_clip(
            image_path=scene.image_path,
            audio_path=scene.audio_path,
            output_path=clip_path
        )
        scene.clip_path = clip_path
        scene.status = SceneStatus.COMPLETED
    except Exception as e:
        scene.status = SceneStatus.FAILED
        scene.error_message = str(e)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        ProjectMetadataManager.update_scene_status(project_id, scene_id, scene)
        
    return scene


# ── Full Pipeline & Status Endpoints ────────────────────────────────────────

@router.get("/projects/{project_id}/scenes", response_model=ProjectMetadata)
async def get_project_scenes(project_id: str):
    """Retrieve full project timeline and metadata."""
    return _get_project_metadata(project_id)


@router.get("/scenes/{scene_id}", response_model=SceneResponse)
async def get_scene(project_id: str, scene_id: str):
    """Retrieve specific scene state."""
    return _get_scene(project_id, scene_id)


async def _process_all_scenes_bg(project_id: str, req: AssetGenerationRequest):
    """Background task to fully render all un-rendered scenes in a project sequentially."""
    try:
        metadata = ProjectMetadataManager.load_metadata(project_id)
        if not metadata:
            return
            
        for scene in metadata.scenes:
            # Generate Audio
            if not scene.audio_path:
                audio_path = os.path.join(ProjectMetadataManager.get_project_dir(project_id), "audio", f"{scene.scene_id}.mp3")
                dur = await AudioGenerationService.generate_audio(scene.narration_text, audio_path, req.voice)
                scene.audio_path = audio_path
                scene.actual_duration = dur
                
            # Generate Image (with Visual Planner enrichment)
            if not scene.image_path:
                img_path = os.path.join(ProjectMetadataManager.get_project_dir(project_id), "images", f"{scene.scene_id}.jpg")
                
                if not scene.enriched_prompt:
                    visual_plan = await VisualPlannerService.enrich_scene_visuals(scene, req.image_style)
                    scene.concept_summary = visual_plan.concept_summary
                    scene.visual_type = visual_plan.visual_type
                    scene.enriched_prompt = visual_plan.enriched_image_prompt
                    scene.negative_prompt = visual_plan.negative_prompt
                    scene.style_preset = req.image_style
                
                await ImageGenerationService.generate_image(
                    prompt=scene.enriched_prompt or scene.visual_prompt, 
                    output_path=img_path, 
                    style_preset=scene.style_preset,
                    negative_prompt=scene.negative_prompt,
                    provider=scene.image_provider or "pollinations"
                )
                scene.image_path = img_path
                
            # Render Clip
            if not scene.clip_path:
                clip_path = os.path.join(ProjectMetadataManager.get_project_dir(project_id), "clips", f"{scene.scene_id}.mp4")
                SceneClipService.render_scene_clip(scene.image_path, scene.audio_path, clip_path)
                scene.clip_path = clip_path
                
            scene.status = SceneStatus.COMPLETED
            ProjectMetadataManager.update_scene_status(project_id, scene.scene_id, scene)
            
        # Update metadata timeline
        metadata = ProjectMetadataManager.load_metadata(project_id)
        metadata.timeline_path = TimelineService.generate_timeline(metadata)
        ProjectMetadataManager.save_metadata(metadata)
        logger.info(f"Background rendering entirely completed for project {project_id}")
        
    except Exception as e:
        logger.error(f"Background cascade rendering failed for {project_id}: {e}")


@router.post("/projects/{project_id}/generate-all-scenes")
async def generate_all_scenes(project_id: str, background_tasks: BackgroundTasks, request: AssetGenerationRequest = AssetGenerationRequest()):
    """Async trigger to run audio+image+clip for all scenes."""
    _get_project_metadata(project_id) # validates project
    logger.info(f"Kicking off background asset generation for project {project_id}...")
    
    background_tasks.add_task(_process_all_scenes_bg, project_id, request)
    return {"status": "started", "message": "Background generation of all scenes has commenced."}
