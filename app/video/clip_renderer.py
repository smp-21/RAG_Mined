import os
from typing import Optional

# Required for moviepy to function properly headless in some environments
os.environ["IMAGEIO_FFMPEG_EXE"] = "ffmpeg"

from moviepy import ImageClip, AudioFileClip
from app.core.logger import get_logger

logger = get_logger(__name__)


class SceneClipService:
    """Renders final video clips by combining static images with synchronized audio."""

    @staticmethod
    def render_scene_clip(image_path: str, audio_path: str, output_path: str) -> Optional[str]:
        """
        Combines an image and an audio file into an MP4 video clip.
        The video duration perfectly matches the audio duration.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found at {image_path}")
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio not found at {audio_path}")
            
        logger.info(f"Rendering scene clip to {output_path}...")
        
        try:
            # 1. Load Audio
            audio_clip = AudioFileClip(audio_path)
            duration = audio_clip.duration
            
            # 2. Load Image and set duration to match audio
            image_clip = ImageClip(image_path)
            video_clip = image_clip.with_duration(duration)
            
            # 3. Attach Audio to Image
            video_clip = video_clip.with_audio(audio_clip)
            
            # 4. Write to file (we use ultrafast preset for swift generation)
            video_clip.write_videofile(
                output_path,
                fps=24,
                codec="libx264",
                audio_codec="aac",
                preset="ultrafast",
                logger=None  # Disable verbose moviepy bar to keep logs clean
            )
            
            # 5. Clean up memory
            audio_clip.close()
            image_clip.close()
            video_clip.close()
            
            return output_path
            
        except Exception as e:
            logger.error(f"Failed to render clip: {e}")
            raise RuntimeError(f"Clip rendering failed: {e}")
