import os
import aiohttp
import urllib.parse
from typing import Optional

# We use edge-tts for high-quality, free async text-to-speech
import edge_tts
from moviepy import AudioFileClip

from app.core.logger import get_logger
from enum import Enum
from google import genai
from google.genai import types

logger = get_logger(__name__)


class AudioGenerationService:
    """Generates TTS audio files using edge-tts and computes their exact duration."""

    @staticmethod
    async def generate_audio(text: str, output_path: str, voice: str = "en-US-AriaNeural") -> Optional[float]:
        """
        Generate MP3 audio from text.
        Returns the exact duration of the generated audio in seconds.
        """
        try:
            logger.info(f"Generating TTS audio with voice {voice}...")
            # We enforce MP3 output to ensure compatibility across moviepy/ffmpeg
            communicate = edge_tts.Communicate(text, voice)
            await communicate.save(output_path)
            
            # Determine precise duration using moviepy
            if os.path.exists(output_path):
                # We load it, get duration, and immediately close it
                with AudioFileClip(output_path) as audio_clip:
                    duration = audio_clip.duration
                return duration
            return None
            
        except Exception as e:
            logger.error(f"Failed to generate audio: {e}")
            raise RuntimeError(f"Audio generation failed: {e}")


class ImageProvider(str, Enum):
    GEMINI = "gemini"
    POLLINATIONS = "pollinations"  # Kept purely for structural fallback
    STABILITY = "stabilityai"
    REPLICATE = "replicate"

class ImageGenerationService:
    """Generates images using AI providers, acting as an abstraction layer for styles and negative prompts."""

    @staticmethod
    async def generate_image(
        prompt: str, 
        output_path: str, 
        style_preset: str = "cinematic_educational",
        negative_prompt: Optional[str] = None,
        provider: str = ImageProvider.GEMINI.value
    ) -> str:
        """
        Produce an image from a prompt. 
        Saves to output_path and returns the path on success.
        """
        logger.info(f"Generating image using provider {provider}...")
        
        # Enforce Gemini as the primary exclusive provider (Phase 5)
        if provider == ImageProvider.GEMINI.value or provider is None:
            return await ImageGenerationService.generate_image_with_gemini(prompt, output_path, style_preset, negative_prompt)
        elif provider == ImageProvider.POLLINATIONS.value:
            return await ImageGenerationService._generate_pollinations(prompt, output_path, style_preset, negative_prompt)
        else:
            raise NotImplementedError(f"Image provider {provider} is not configured yet.")

    @staticmethod
    async def generate_image_with_gemini(prompt: str, output_path: str, style_preset: str, negative_prompt: Optional[str]) -> str:
        """Phase 5: Exclusive Imagen 3 image generation directly through the Gemini API."""
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            logger.warning("GEMINI_API_KEY missing! Falling back to pollinations for safe execution.")
            return await ImageGenerationService._generate_pollinations(prompt, output_path, style_preset, negative_prompt)
            
        final_prompt = f"{prompt}. Emphasize the style: {style_preset}. Ensure high detail, educational clarity, and precise scientific composition."
        logger.info(f"Gemini Imagen 3 Prompt: '{final_prompt[:75]}...'")
        
        try:
            client = genai.Client(api_key=api_key)
            result = client.models.generate_images(
                model='imagen-3.0-generate-001',
                prompt=final_prompt,
                config=types.GenerateImagesConfig(
                    number_of_images=1,
                    output_mime_type="image/jpeg",
                    aspect_ratio="1:1",  # Gives exactly 1024x1024 default resolution in Imagen 3
                    negative_prompt=negative_prompt
                )
            )
            
            for generated_image in result.generated_images:
                with open(output_path, "wb") as f:
                    f.write(generated_image.image.image_bytes)
                return output_path
                
            raise RuntimeError("Gemini returned a 200 OK but the image_bytes payload was empty.")
            
        except Exception as e:
            logger.error(f"Gemini Imagen generation failed: {e}")
            logger.info("Falling back to Pollinations due to Gemini failure.")
            return await ImageGenerationService._generate_pollinations(prompt, output_path, style_preset, negative_prompt)

    @staticmethod
    async def _generate_pollinations(prompt: str, output_path: str, style_preset: str, negative_prompt: Optional[str]) -> str:
        # Append style instructions to ensure a consistent educational visual language
        full_prompt = f"{prompt}, style: {style_preset}"
        
        # Pollinations supports negative prompts via query params in the new API design
        encoded_prompt = urllib.parse.quote(full_prompt)
        url = f"https://image.pollinations.ai/prompt/{encoded_prompt}?width=1280&height=720&nologo=true"
        
        if negative_prompt:
            enc_neg = urllib.parse.quote(negative_prompt)
            url += f"&negative={enc_neg}"
            
        try:
            logger.info(f"Pollinations Prompt: '{prompt[:75]}...'")
            
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EducationalScriptAgent/1.0"
            }
            async with aiohttp.ClientSession(headers=headers) as session:
                async with session.get(url) as response:
                    if response.status == 200:
                        image_data = await response.read()
                        with open(output_path, "wb") as f:
                            f.write(image_data)
                        return output_path
                    else:
                        raise RuntimeError(f"Image API returned {response.status}")
                        
        except Exception as e:
            logger.warning(f"Primary pollinations image generation failed ({e}). Falling back to dummy text image.")
            # Fallback to a highly reliable dummy image service so the pipeline never breaks
            fallback_text = urllib.parse.quote(prompt[:30] + "...")
            fallback_url = f"https://dummyimage.com/1280x720/1a1a1a/e0a96d.png&text={fallback_text}"
            
            async with aiohttp.ClientSession() as session:
                async with session.get(fallback_url) as response:
                    if response.status == 200:
                        with open(output_path, "wb") as f:
                            f.write(await response.read())
                        return output_path
                    else:
                        raise RuntimeError(f"Fallback dummy generation also failed: {response.status}")
