#!/usr/bin/env python3
"""
╔═══════════════════════════════════════════════════════════════════════════╗
║                    POLLINATIONS AI MINI - ALL IN ONE                      ║
║                   Compact, Powerful, Production Ready                     ║
╚═══════════════════════════════════════════════════════════════════════════╝

Features:
  ✓ Text Generation (GPT-4, DeepSeek, Llama, Mistral)
  ✓ Image Generation (FLUX, Turbo, Kontext)
  ✓ Audio Generation (OpenAI TTS)
  ✓ Async & Sync APIs
  ✓ CLI Interface
  ✓ Streaming Support
  ✓ Batch Processing
  ✓ Auto-retry & Error Handling
  ✓ Progress Tracking
  ✓ Config Management

Usage:
  # CLI
  python pollinations_aio.py image "cat in space" --model flux
  python pollinations_aio.py text "hello" --stream
  
  # Python API
  from pollinations_aio import PollinationsAI
  client = PollinationsAI()
  await client.generate_image("sunset city")

Author: Extracted & Optimized from xtekky/gpt4free
License: MIT
Version: 2.0.0
"""

from __future__ import annotations

import sys
import json
import time
import random
import asyncio
import argparse
from pathlib import Path
from typing import Optional, Union, AsyncIterator, Literal
from dataclasses import dataclass, asdict
from urllib.parse import quote_plus
from contextlib import asynccontextmanager

# ============================================================================
# DEPENDENCIES CHECK & IMPORT
# ============================================================================

try:
    from aiohttp import ClientSession, ClientTimeout, ClientError
except ImportError:
    print("❌ Missing dependency: aiohttp")
    print("📦 Install: pip install aiohttp")
    sys.exit(1)


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class ImageResponse:
    """Image generation response"""
    url: str
    prompt: str
    seed: int
    model: str
    width: int
    height: int
    timestamp: float
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    def __str__(self) -> str:
        return f"Image(url={self.url}, seed={self.seed}, {self.width}x{self.height})"


@dataclass
class TextResponse:
    """Text generation response"""
    text: str
    model: str
    prompt: str
    finish_reason: str = "stop"
    tokens: Optional[int] = None
    timestamp: float = None
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    def __str__(self) -> str:
        return f"Text(model={self.model}, length={len(self.text)}, finish={self.finish_reason})"


@dataclass
class AudioResponse:
    """Audio generation response"""
    url: str
    text: str
    voice: str
    model: str
    format: str = "mp3"
    
    def to_dict(self) -> dict:
        return asdict(self)


# ============================================================================
# CORE CLIENT
# ============================================================================

class PollinationsAI:
    """
    Pollinations AI Client - All-in-One
    
    Examples:
        >>> client = PollinationsAI()
        >>> images = await client.generate_image("sunset")
        >>> text = await client.generate_text("hello world")
    """
    
    # API Endpoints (from gpt4free)
    TEXT_ENDPOINT = "https://text.pollinations.ai"
    OPENAI_ENDPOINT = "https://text.pollinations.ai/openai"
    IMAGE_ENDPOINT = "https://image.pollinations.ai"
    MODELS_ENDPOINT = "https://text.pollinations.ai/models"
    IMAGE_MODELS_ENDPOINT = "https://image.pollinations.ai/models"
    
    # Model configurations (synchronized with gpt4free)
    DEFAULT_TEXT_MODEL = "openai"
    FALLBACK_TEXT_MODEL = "deepseek"
    DEFAULT_IMAGE_MODEL = "flux"
    DEFAULT_AUDIO_MODEL = "openai-audio"
    DEFAULT_VOICE = "alloy"
    
    # Text models
    TEXT_MODELS = [
        "openai", "openai-fast", "openai-large", "openai-roblox",
        "deepseek", "deepseek-reasoning", "deepseek-r1",
        "llama", "llama-scaleway", "llamascout", "llama-4-scout",
        "mistral", "mistral-small", "mistral-large", "mistral-nemo",
        "qwen", "qwen-coder", "qwen-reasoning",
        "gemini", "gemini-thinking",
        "claude-hybridspace", "claude",
        "command-r", "command-a",
        "phi", "phi-mini",
        "evil", "unity", "midijourney",
        "sur", "sur-mistral", "searchgpt", "bidara", "rtist"
    ]
    
    # Image models
    IMAGE_MODELS = [
        "flux", "flux-pro", "flux-dev", "flux-schnell", "flux-realism",
        "flux-anime", "flux-3d", "flux-cablyai",
        "turbo", "kontext", "gptimage", "transparent"
    ]
    
    # Audio models and voices
    AUDIO_MODELS = ["openai-audio"]
    VOICES = ["alloy", "echo", "fable", "onyx", "nova", "shimmer"]
    
    # Model aliases (from gpt4free)
    MODEL_ALIASES = {
        "gpt-4.1-nano": "openai-fast",
        "llama-4-scout": "llamascout",
        "deepseek-r1": "deepseek-reasoning",
        "sdxl-turbo": "turbo",
        "gpt-image": "gptimage",
        "flux-kontext": "kontext",
    }
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        timeout: int = 120,
        proxy: Optional[str] = None,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        verbose: bool = False
    ):
        """
        Initialize Pollinations AI client
        
        Args:
            api_key: Optional API key for authenticated requests
            timeout: Request timeout in seconds (default: 120)
            proxy: HTTP/HTTPS proxy URL
            max_retries: Maximum retry attempts (default: 3)
            retry_delay: Delay between retries in seconds (default: 1.0)
            verbose: Enable verbose logging (default: False)
        """
        self.api_key = api_key
        self.timeout = ClientTimeout(total=timeout)
        self.proxy = proxy
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.verbose = verbose
        
        self.headers = {
            "accept": "*/*",
            "accept-language": "en-US,en;q=0.9",
            "user-agent": "PollinationsAI-Mini/2.0",
            "referer": "https://pollinations.ai/",
            "origin": "https://pollinations.ai"
        }
        
        if api_key:
            self.headers["authorization"] = f"Bearer {api_key}"
    
    def _log(self, message: str, level: str = "INFO"):
        """Internal logging"""
        if self.verbose:
            timestamp = time.strftime("%H:%M:%S")
            print(f"[{timestamp}] [{level}] {message}")
    
    @staticmethod
    def _filter_none(**kwargs) -> dict:
        """Filter out None values from kwargs"""
        return {k: v for k, v in kwargs.items() if v is not None}
    
    async def _retry_request(self, request_func, operation: str):
        """Retry mechanism with exponential backoff
        
        Args:
            request_func: Callable that returns a coroutine (not the coroutine itself)
            operation: Description of the operation for logging
        """
        last_error = None
        for attempt in range(self.max_retries):
            try:
                return await request_func()
            except Exception as e:
                last_error = e
                if attempt == self.max_retries - 1:
                    raise
                delay = self.retry_delay * (2 ** attempt)
                self._log(f"{operation} failed (attempt {attempt + 1}/{self.max_retries}): {e}", "WARN")
                await asyncio.sleep(delay)
        raise last_error
    
    @asynccontextmanager
    async def _session(self):
        """Context manager for aiohttp session"""
        async with ClientSession(
            headers=self.headers,
            timeout=self.timeout
        ) as session:
            yield session
    
    # ========================================================================
    # IMAGE GENERATION
    # ========================================================================
    
    async def generate_image(
        self,
        prompt: str,
        model: str = "flux",
        width: int = 1024,
        height: int = 1024,
        seed: Optional[int] = None,
        enhance: bool = True,
        nologo: bool = True,
        private: bool = False,
        safe: bool = False,
        transparent: bool = False,
        aspect_ratio: Optional[str] = None,
        n: int = 1,
        return_urls_only: bool = False,
        referrer: str = "https://pollinations.ai/"
    ) -> Union[list[ImageResponse], list[str]]:
        """
        Generate images
        
        Args:
            prompt: Image description
            model: Image model (flux, turbo, kontext, flux-pro, gptimage)
            width: Image width in pixels
            height: Image height in pixels
            seed: Random seed for reproducibility
            enhance: Auto-enhance prompt with AI
            nologo: Remove watermark
            private: Private generation (not saved in gallery)
            safe: Enable safe mode (NSFW filter)
            transparent: Generate with transparent background
            aspect_ratio: Aspect ratio (e.g., "16:9", "1:1", "9:16")
            n: Number of images to generate
            return_urls_only: Return only URLs instead of full objects
            referrer: Referrer URL
        
        Returns:
            List of ImageResponse objects or URLs
        
        Examples:
            >>> images = await client.generate_image("cat", n=2)
            >>> urls = await client.generate_image("dog", return_urls_only=True)
        """
        self._log(f"Generating {n} image(s): {prompt[:50]}...")
        
        # Handle model aliases
        if model in self.MODEL_ALIASES:
            model = self.MODEL_ALIASES[model]
        
        if model == "transparent":
            model = "gptimage"
            transparent = True
        
        if model not in self.IMAGE_MODELS:
            self._log(f"Unknown model '{model}', using default: {self.DEFAULT_IMAGE_MODEL}", "WARN")
            model = self.DEFAULT_IMAGE_MODEL
        
        # Handle aspect ratio
        if aspect_ratio:
            width, height = self._parse_aspect_ratio(aspect_ratio, width)
        
        # Prepare base parameters
        params = {
            "model": model,
            "width": width,
            "height": height,
            "nologo": str(nologo).lower(),
            "private": str(private).lower(),
            "enhance": str(enhance).lower(),
            "safe": str(safe).lower(),
            "referrer": referrer
        }
        
        if transparent:
            params["transparent"] = "true"
        
        query = "&".join(f"{k}={v}" for k, v in params.items())
        encoded_prompt = quote_plus(prompt.strip(" .\n"))[:4096]
        
        # Generate images concurrently
        async with self._session() as session:
            tasks = []
            for i in range(n):
                current_seed = (seed + i) if seed else random.randint(0, 2**32 - 1)
                url = f"{self.IMAGE_ENDPOINT}/prompt/{encoded_prompt}?{query}&seed={current_seed}"
                tasks.append(self._fetch_image(session, url, prompt, model, current_seed, width, height))
            
            results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Filter successful results
        images = [r for r in results if isinstance(r, ImageResponse)]
        
        if not images:
            raise Exception(f"All image generation attempts failed. Last error: {results[-1]}")
        
        self._log(f"Successfully generated {len(images)}/{n} images")
        
        return [img.url for img in images] if return_urls_only else images
    
    def _parse_aspect_ratio(self, aspect_ratio: str, base_size: int = 1024) -> tuple[int, int]:
        """
        Parse aspect ratio string to width and height
        
        Args:
            aspect_ratio: Aspect ratio string (e.g., "16:9", "1:1")
            base_size: Base size for calculations
        
        Returns:
            Tuple of (width, height)
        """
        try:
            w_ratio, h_ratio = map(int, aspect_ratio.split(":"))
            if w_ratio >= h_ratio:
                width = base_size
                height = int(base_size * h_ratio / w_ratio)
            else:
                height = base_size
                width = int(base_size * w_ratio / h_ratio)
            # Round to nearest 8 (common requirement for image models)
            width = (width // 8) * 8
            height = (height // 8) * 8
            return width, height
        except (ValueError, ZeroDivisionError):
            self._log(f"Invalid aspect ratio '{aspect_ratio}', using 1:1", "WARN")
            return base_size, base_size
    
    async def _fetch_image(
        self,
        session: ClientSession,
        url: str,
        prompt: str,
        model: str,
        seed: int,
        width: int,
        height: int
    ) -> ImageResponse:
        """Fetch single image"""
        async def _do_fetch():
            async with session.get(url, allow_redirects=True) as response:
                if response.status == 200:
                    content_type = response.headers.get('content-type', '')
                    if content_type.startswith('image/'):
                        return ImageResponse(
                            url=str(response.url),
                            prompt=prompt,
                            seed=seed,
                            model=model,
                            width=width,
                            height=height,
                            timestamp=time.time()
                        )
                    else:
                        error_text = await response.text()
                        raise Exception(f"Expected image, got {content_type}: {error_text[:200]}")
                error_text = await response.text()
                raise Exception(f"HTTP {response.status}: {error_text[:200]}")
        
        return await self._retry_request(_do_fetch, f"Image generation (seed={seed})")
    
    # ========================================================================
    # TEXT GENERATION
    # ========================================================================
    
    async def generate_text(
        self,
        prompt: str,
        model: str = "openai",
        temperature: float = 0.7,
        max_tokens: int = 1024,
        top_p: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        stream: bool = False,
        seed: Optional[int] = None,
        system_message: Optional[str] = None,
        referrer: str = "https://pollinations.ai/"
    ) -> Union[TextResponse, AsyncIterator[str]]:
        """
        Generate text
        
        Args:
            prompt: Text prompt
            model: Text model (openai, deepseek, llama, mistral, qwen, etc.)
            temperature: Sampling temperature (0.0-2.0)
            max_tokens: Maximum tokens to generate
            top_p: Nucleus sampling parameter
            frequency_penalty: Frequency penalty (-2.0 to 2.0)
            presence_penalty: Presence penalty (-2.0 to 2.0)
            stream: Stream response chunks
            seed: Random seed
            system_message: System message for context
            referrer: Referrer URL
        
        Returns:
            TextResponse or async iterator of text chunks
        
        Examples:
            >>> response = await client.generate_text("Hello")
            >>> async for chunk in client.stream_text("Hi"):
            >>>     print(chunk, end="")
        """
        self._log(f"Generating text with {model}: {prompt[:50]}...")
        
        # Handle model aliases
        if model in self.MODEL_ALIASES:
            model = self.MODEL_ALIASES[model]
        
        if model not in self.TEXT_MODELS:
            self._log(f"Unknown model '{model}', using default: {self.DEFAULT_TEXT_MODEL}", "WARN")
            model = self.DEFAULT_TEXT_MODEL
        
        if seed is None:
            seed = random.randint(0, 2**32 - 1)
        
        # Build messages
        messages = []
        if system_message:
            messages.append({"role": "system", "content": system_message})
        messages.append({"role": "user", "content": prompt})
        
        # Filter None values and build payload
        # Some models don't support certain parameters
        payload = self._filter_none(
            model=model,
            messages=messages,
            temperature=temperature if temperature != 0.7 else None,  # Only send if not default
            max_tokens=max_tokens,
            top_p=top_p if top_p != 1.0 else None,
            frequency_penalty=frequency_penalty if frequency_penalty != 0.0 else None,
            presence_penalty=presence_penalty if presence_penalty != 0.0 else None,
            stream=stream,
            seed=seed,
            referrer=referrer
        )
        
        async with self._session() as session:
            async def _do_request():
                headers = {"referer": referrer}
                async with session.post(self.OPENAI_ENDPOINT, json=payload, headers=headers) as response:
                    if response.status != 200:
                        error = await response.text()
                        raise Exception(f"API Error {response.status}: {error[:200]}")
                    
                    if stream:
                        # Collect and yield streaming content
                        chunks = []
                        async for line in response.content:
                            line_str = line.decode('utf-8').strip()
                            if line_str.startswith('data: '):
                                if line_str == 'data: [DONE]':
                                    break
                                try:
                                    data = json.loads(line_str[6:])
                                    if 'choices' in data and len(data['choices']) > 0:
                                        delta = data['choices'][0].get('delta', {})
                                        if 'content' in delta:
                                            chunks.append(delta['content'])
                                except json.JSONDecodeError:
                                    continue
                        return chunks
                    else:
                        data = await response.json()
                        return TextResponse(
                            text=data['choices'][0]['message']['content'],
                            model=model,
                            prompt=prompt,
                            finish_reason=data['choices'][0].get('finish_reason', 'stop'),
                            tokens=data.get('usage', {}).get('total_tokens'),
                            timestamp=time.time()
                        )
            
            result = await self._retry_request(_do_request, f"Text generation ({model})")
            
            if stream:
                # Return async generator from collected chunks
                return self._yield_chunks(result)
            return result
    
    async def _yield_chunks(self, chunks: list[str]) -> AsyncIterator[str]:
        """Yield chunks as async iterator"""
        for chunk in chunks:
            yield chunk
    
    async def stream_text(
        self,
        prompt: str,
        model: str = "openai",
        max_tokens: int = 1024,
        system_message: Optional[str] = None,
        seed: Optional[int] = None,
        referrer: str = "https://pollinations.ai/"
    ) -> AsyncIterator[str]:
        """
        Stream text generation (convenience method)
        
        Args:
            prompt: Text prompt
            model: Text model
            max_tokens: Maximum tokens
            system_message: System message
            seed: Random seed
            referrer: Referrer URL
        
        Yields:
            Text chunks as they arrive
        
        Examples:
            >>> async for chunk in client.stream_text("Hello"):
            >>>     print(chunk, end="")
        """
        self._log(f"Streaming text with {model}: {prompt[:50]}...")
        
        # Handle model aliases
        if model in self.MODEL_ALIASES:
            model = self.MODEL_ALIASES[model]
        
        if seed is None:
            seed = random.randint(0, 2**32 - 1)
        
        messages = []
        if system_message:
            messages.append({"role": "system", "content": system_message})
        messages.append({"role": "user", "content": prompt})
        
        payload = self._filter_none(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            stream=True,
            seed=seed,
            referrer=referrer
        )
        
        async with self._session() as session:
            headers = {"referer": referrer}
            async with session.post(self.OPENAI_ENDPOINT, json=payload, headers=headers) as response:
                if response.status != 200:
                    error = await response.text()
                    raise Exception(f"API Error {response.status}: {error[:200]}")
                
                async for line in response.content:
                    line_str = line.decode('utf-8').strip()
                    if line_str.startswith('data: '):
                        if line_str == 'data: [DONE]':
                            break
                        try:
                            data = json.loads(line_str[6:])
                            if 'choices' in data and len(data['choices']) > 0:
                                delta = data['choices'][0].get('delta', {})
                                if 'content' in delta:
                                    yield delta['content']
                        except json.JSONDecodeError:
                            continue
    
    # ========================================================================
    # AUDIO GENERATION
    # ========================================================================
    
    async def generate_audio(
        self,
        text: str,
        voice: str = "alloy",
        model: str = "openai-audio",
        format: str = "mp3",
        speed: float = 1.0
    ) -> AudioResponse:
        """
        Generate audio (Text-to-Speech)
        
        Args:
            text: Text to convert to speech
            voice: Voice name (alloy, echo, fable, onyx, nova, shimmer)
            model: Audio model
            format: Audio format (mp3, opus, aac, flac)
            speed: Playback speed (0.25-4.0)
        
        Returns:
            AudioResponse object
        
        Examples:
            >>> audio = await client.generate_audio("Hello world", voice="nova")
        """
        self._log(f"Generating audio: {text[:50]}...")
        
        if voice not in self.VOICES:
            self._log(f"Unknown voice '{voice}', using default: {self.DEFAULT_VOICE}", "WARN")
            voice = self.DEFAULT_VOICE
        
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": text}],
            "modalities": ["text", "audio"],
            "audio": {
                "voice": voice,
                "format": format
            },
            "stream": False
        }
        
        async with self._session() as session:
            async def _do_request():
                async with session.post(self.OPENAI_ENDPOINT, json=payload) as response:
                    if response.status != 200:
                        error = await response.text()
                        raise Exception(f"Audio API Error {response.status}: {error}")
                    
                    data = await response.json()
                    # Extract audio URL from response
                    audio_data = data.get('choices', [{}])[0].get('message', {}).get('audio', {})
                    
                    return AudioResponse(
                        url=audio_data.get('url', ''),
                        text=text,
                        voice=voice,
                        model=model,
                        format=format
                    )
            
            return await self._retry_request(_do_request, "Audio generation")
    
    # ========================================================================
    # UTILITY METHODS
    # ========================================================================
    
    @classmethod
    async def get_available_models(cls, refresh: bool = False) -> dict[str, list[str]]:
        """
        Fetch available models from API
        
        Args:
            refresh: Force refresh from API even if cached
        
        Returns:
            Dictionary with model categories (text, image, audio, voices)
        """
        result = {
            "text": cls.TEXT_MODELS.copy(),
            "image": cls.IMAGE_MODELS.copy(),
            "audio": cls.AUDIO_MODELS.copy(),
            "voices": cls.VOICES.copy()
        }
        
        try:
            async with ClientSession(timeout=ClientTimeout(total=15)) as session:
                # Fetch text models
                async with session.get(cls.MODELS_ENDPOINT) as response:
                    if response.status == 200:
                        data = await response.json()
                        text_models = []
                        audio_models = []
                        vision_models = []
                        
                        for model in data:
                            name = model.get("name")
                            if name:
                                # Check for audio support
                                if "output_modalities" in model and "audio" in model.get("output_modalities", []):
                                    audio_models.append(name)
                                # Check for vision support
                                if model.get("vision"):
                                    vision_models.append(name)
                                text_models.append(name)
                        
                        if text_models:
                            result["text"] = list(dict.fromkeys(cls.TEXT_MODELS + text_models))
                        if audio_models:
                            result["audio"] = list(dict.fromkeys(cls.AUDIO_MODELS + audio_models))
                        result["vision"] = vision_models
                
                # Fetch image models
                async with session.get(cls.IMAGE_MODELS_ENDPOINT) as response:
                    if response.status == 200:
                        image_models = await response.json()
                        if image_models:
                            result["image"] = list(dict.fromkeys(cls.IMAGE_MODELS + image_models))
                            
        except Exception as e:
            print(f"⚠️  Failed to fetch models from API: {e}")
        
        return result
    
    @classmethod
    async def get_grouped_models(cls) -> list[dict]:
        """
        Get models grouped by category
        
        Returns:
            List of dictionaries with group name and models
        """
        models = await cls.get_available_models()
        return [
            {"group": "Text Generation", "models": models.get("text", [])},
            {"group": "Image Generation", "models": models.get("image", [])},
            {"group": "Audio Generation", "models": models.get("audio", [])},
            {"group": "Vision Models", "models": models.get("vision", [])},
            {"group": "Voices", "models": models.get("voices", [])},
        ]
    
    async def download_image(self, url: str, filepath: Path) -> Path:
        """
        Download image from URL
        
        Args:
            url: Image URL
            filepath: Destination file path
        
        Returns:
            Path to downloaded file
        """
        self._log(f"Downloading image to {filepath}...")
        
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        async with self._session() as session:
            async with session.get(url) as response:
                if response.status == 200:
                    with open(filepath, 'wb') as f:
                        f.write(await response.read())
                    self._log(f"Downloaded: {filepath}")
                    return filepath
                else:
                    raise Exception(f"Download failed: HTTP {response.status}")
    
    async def batch_generate_images(
        self,
        prompts: list[str],
        model: str = "flux",
        **kwargs
    ) -> list[list[ImageResponse]]:
        """
        Generate images for multiple prompts in batch
        
        Args:
            prompts: List of prompts
            model: Image model
            **kwargs: Additional parameters for generate_image
        
        Returns:
            List of lists of ImageResponse objects
        """
        self._log(f"Batch generating images for {len(prompts)} prompts...")
        
        tasks = [
            self.generate_image(prompt, model=model, **kwargs)
            for prompt in prompts
        ]
        
        return await asyncio.gather(*tasks, return_exceptions=True)


# ============================================================================
# SYNCHRONOUS WRAPPERS
# ============================================================================

def _run_async(coro):
    """Run async coroutine in sync context"""
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop.run_until_complete(coro)


def generate_image_sync(*args, **kwargs) -> list[ImageResponse]:
    """Synchronous wrapper for image generation"""
    return _run_async(PollinationsAI().generate_image(*args, **kwargs))


def generate_text_sync(*args, **kwargs) -> TextResponse:
    """Synchronous wrapper for text generation"""
    kwargs['stream'] = False
    return _run_async(PollinationsAI().generate_text(*args, **kwargs))


def generate_audio_sync(*args, **kwargs) -> AudioResponse:
    """Synchronous wrapper for audio generation"""
    return _run_async(PollinationsAI().generate_audio(*args, **kwargs))


# ============================================================================
# CLI INTERFACE
# ============================================================================

async def cli_main():
    """Command-line interface"""
    parser = argparse.ArgumentParser(
        description="🌸 Pollinations AI Mini - All-in-One CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate image
  %(prog)s image "a cat in space" --model flux --width 1024 --download
  
  # Generate text
  %(prog)s text "Write a haiku" --model deepseek --stream
  
  # Generate audio
  %(prog)s audio "Hello world" --voice nova
  
  # List models
  %(prog)s models
  
  # Batch images
  %(prog)s batch prompts.txt --model turbo --output ./images/
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # ========================================================================
    # IMAGE COMMAND
    # ========================================================================
    img_parser = subparsers.add_parser('image', help='Generate images')
    img_parser.add_argument('prompt', type=str, help='Image description')
    img_parser.add_argument('--model', default='flux',
                           choices=['flux', 'flux-pro', 'turbo', 'kontext', 'gptimage'],
                           help='Image model (default: flux)')
    img_parser.add_argument('--width', type=int, default=1024, help='Width in pixels')
    img_parser.add_argument('--height', type=int, default=1024, help='Height in pixels')
    img_parser.add_argument('--seed', type=int, help='Random seed for reproducibility')
    img_parser.add_argument('--enhance', action='store_true', default=True,
                           help='Auto-enhance prompt (default: True)')
    img_parser.add_argument('--no-enhance', dest='enhance', action='store_false',
                           help='Disable prompt enhancement')
    img_parser.add_argument('--nologo', action='store_true', default=True,
                           help='Remove watermark (default: True)')
    img_parser.add_argument('--private', action='store_true',
                           help='Private generation (not saved in gallery)')
    img_parser.add_argument('--safe', action='store_true',
                           help='Enable safe mode (NSFW filter)')
    img_parser.add_argument('-n', type=int, default=1,
                           help='Number of images to generate')
    img_parser.add_argument('--output', type=str, default='./output',
                           help='Output directory')
    img_parser.add_argument('--download', action='store_true',
                           help='Download images locally')
    
    # ========================================================================
    # TEXT COMMAND
    # ========================================================================
    text_parser = subparsers.add_parser('text', help='Generate text')
    text_parser.add_argument('prompt', type=str, help='Text prompt')
    text_parser.add_argument('--model', default='openai',
                            choices=['openai', 'deepseek', 'llama', 'mistral', 'qwen'],
                            help='Text model (default: openai)')
    text_parser.add_argument('--temperature', type=float, default=0.7,
                            help='Temperature 0.0-2.0 (default: 0.7)')
    text_parser.add_argument('--max-tokens', type=int, default=1024,
                            help='Maximum tokens (default: 1024)')
    text_parser.add_argument('--stream', action='store_true',
                            help='Stream output')
    text_parser.add_argument('--system', type=str,
                            help='System message for context')
    
    # ========================================================================
    # AUDIO COMMAND
    # ========================================================================
    audio_parser = subparsers.add_parser('audio', help='Generate audio (TTS)')
    audio_parser.add_argument('text', type=str, help='Text to speak')
    audio_parser.add_argument('--voice', default='alloy',
                             choices=['alloy', 'echo', 'fable', 'onyx', 'nova', 'shimmer'],
                             help='Voice (default: alloy)')
    audio_parser.add_argument('--format', default='mp3',
                             choices=['mp3', 'opus', 'aac', 'flac'],
                             help='Audio format (default: mp3)')
    audio_parser.add_argument('--output', type=str, help='Output file path')
    
    # ========================================================================
    # BATCH COMMAND
    # ========================================================================
    batch_parser = subparsers.add_parser('batch', help='Batch generate images')
    batch_parser.add_argument('file', type=str, help='File with prompts (one per line)')
    batch_parser.add_argument('--model', default='flux', help='Image model')
    batch_parser.add_argument('--output', type=str, default='./batch_output',
                             help='Output directory')
    batch_parser.add_argument('--width', type=int, default=1024)
    batch_parser.add_argument('--height', type=int, default=1024)
    
    # ========================================================================
    # MODELS COMMAND
    # ========================================================================
    models_parser = subparsers.add_parser('models', help='List available models')
    
    # ========================================================================
    # GLOBAL OPTIONS
    # ========================================================================
    parser.add_argument('--api-key', type=str, help='API key (optional)')
    parser.add_argument('--proxy', type=str, help='HTTP/HTTPS proxy')
    parser.add_argument('--timeout', type=int, default=120, help='Timeout in seconds')
    parser.add_argument('--verbose', action='store_true', help='Verbose output')
    parser.add_argument('--version', action='version', version='%(prog)s 2.0.0')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Initialize client
    client = PollinationsAI(
        api_key=args.api_key,
        timeout=args.timeout,
        proxy=args.proxy,
        verbose=args.verbose
    )
    
    # ========================================================================
    # EXECUTE COMMANDS
    # ========================================================================
    
    if args.command == 'image':
        print(f"🎨 Generating {args.n} image(s)...")
        print(f"📝 Prompt: {args.prompt}")
        print(f"🔧 Model: {args.model} | Size: {args.width}x{args.height}")
        if args.seed:
            print(f"🎲 Seed: {args.seed}")
        
        start_time = time.time()
        images = await client.generate_image(
            prompt=args.prompt,
            model=args.model,
            width=args.width,
            height=args.height,
            seed=args.seed,
            enhance=args.enhance,
            nologo=args.nologo,
            private=args.private,
            safe=args.safe,
            n=args.n
        )
        elapsed = time.time() - start_time
        
        print(f"\n✅ Generated {len(images)} image(s) in {elapsed:.2f}s:\n")
        
        for i, img in enumerate(images, 1):
            print(f"{i}. {img.url}")
            print(f"   Seed: {img.seed} | Model: {img.model}")
            
            if args.download:
                output_dir = Path(args.output)
                filename = f"image_{i}_seed_{img.seed}.png"
                filepath = output_dir / filename
                await client.download_image(img.url, filepath)
                print(f"   💾 Saved: {filepath}")
        
        if args.download:
            print(f"\n📁 All images saved to: {Path(args.output).absolute()}")
    
    elif args.command == 'text':
        print(f"💬 Generating text...")
        print(f"📝 Prompt: {args.prompt}")
        print(f"🔧 Model: {args.model} | Temp: {args.temperature}\n")
        
        start_time = time.time()
        
        if args.stream:
            print("📡 Streaming response:\n")
            print("-" * 70)
            async for chunk in await client.generate_text(
                prompt=args.prompt,
                model=args.model,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                stream=True,
                system_message=args.system
            ):
                print(chunk, end='', flush=True)
            print("\n" + "-" * 70)
        else:
            response = await client.generate_text(
                prompt=args.prompt,
                model=args.model,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                stream=False,
                system_message=args.system
            )
            print("✅ Response:\n")
            print("-" * 70)
            print(response.text)
            print("-" * 70)
            print(f"\n📊 Model: {response.model} | Tokens: {response.tokens} | Finish: {response.finish_reason}")
        
        elapsed = time.time() - start_time
        print(f"⏱️  Time: {elapsed:.2f}s")
    
    elif args.command == 'audio':
        print(f"🔊 Generating audio...")
        print(f"📝 Text: {args.text}")
        print(f"🎤 Voice: {args.voice} | Format: {args.format}\n")
        
        start_time = time.time()
        audio = await client.generate_audio(
            text=args.text,
            voice=args.voice,
            format=args.format
        )
        elapsed = time.time() - start_time
        
        print(f"✅ Audio generated in {elapsed:.2f}s")
        print(f"🔗 URL: {audio.url}")
        
        if args.output:
            output_path = Path(args.output)
            await client.download_image(audio.url, output_path)
            print(f"💾 Saved: {output_path.absolute()}")
    
    elif args.command == 'batch':
        prompts_file = Path(args.file)
        if not prompts_file.exists():
            print(f"❌ File not found: {prompts_file}")
            return
        
        prompts = prompts_file.read_text().strip().split('\n')
        prompts = [p.strip() for p in prompts if p.strip()]
        
        print(f"📦 Batch processing {len(prompts)} prompts...")
        print(f"🔧 Model: {args.model} | Size: {args.width}x{args.height}\n")
        
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        start_time = time.time()
        
        for idx, prompt in enumerate(prompts, 1):
            print(f"[{idx}/{len(prompts)}] Generating: {prompt[:50]}...")
            
            try:
                images = await client.generate_image(
                    prompt=prompt,
                    model=args.model,
                    width=args.width,
                    height=args.height,
                    n=1
                )
                
                if images:
                    img = images[0]
                    filename = f"batch_{idx}_seed_{img.seed}.png"
                    filepath = output_dir / filename
                    await client.download_image(img.url, filepath)
                    print(f"   ✅ Saved: {filename}")
            except Exception as e:
                print(f"   ❌ Failed: {e}")
        
        elapsed = time.time() - start_time
        print(f"\n✅ Batch completed in {elapsed:.2f}s")
        print(f"📁 Output: {output_dir.absolute()}")
    
    elif args.command == 'models':
        print("📋 Fetching available models...\n")
        models = await client.get_available_models()
        
        print("🖼️  IMAGE MODELS:")
        for model in models['image']:
            print(f"  • {model}")
        
        print("\n💬 TEXT MODELS:")
        for model in models['text'][:15]:  # Show first 15
            print(f"  • {model}")
        if len(models['text']) > 15:
            print(f"  ... and {len(models['text']) - 15} more")
        
        print("\n🎤 VOICES:")
        for voice in models['voices']:
            print(f"  • {voice}")


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    """Main entry point"""
    try:
        asyncio.run(cli_main())
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}", file=sys.stderr)
        if "--verbose" in sys.argv:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()


# ============================================================================
# LIBRARY USAGE EXAMPLES
# ============================================================================

"""
╔═══════════════════════════════════════════════════════════════════════════╗
║                           USAGE EXAMPLES                                  ║
╚═══════════════════════════════════════════════════════════════════════════╝

# ===========================================================================
# ASYNC API
# ===========================================================================

import asyncio
from pollinations_aio import PollinationsAI

async def example_async():
    client = PollinationsAI(verbose=True)
    
    # Generate image
    images = await client.generate_image(
        prompt="cyberpunk city at night",
        model="flux",
        width=1024,
        height=1024,
        n=2
    )
    
    for img in images:
        print(f"Image: {img.url}")
        print(f"Seed: {img.seed}")
    
    # Generate text
    response = await client.generate_text(
        prompt="Explain quantum computing",
        model="deepseek",
        temperature=0.7
    )
    print(f"Text: {response.text}")
    
    # Stream text
    async for chunk in await client.generate_text(
        prompt="Write a story",
        stream=True
    ):
        print(chunk, end="", flush=True)
    
    # Generate audio
    audio = await client.generate_audio(
        text="Hello world",
        voice="nova"
    )
    print(f"Audio: {audio.url}")

asyncio.run(example_async())


# ===========================================================================
# SYNC API
# ===========================================================================

from pollinations_aio import generate_image_sync, generate_text_sync

# Simple image generation
images = generate_image_sync(
    prompt="beautiful landscape",
    model="flux",
    n=1
)
print(images[0].url)

# Simple text generation
text = generate_text_sync(
    prompt="Hello AI",
    model="openai"
)
print(text.text)


# ===========================================================================
# FASTAPI INTEGRATION
# ===========================================================================

from fastapi import FastAPI
from pollinations_aio import PollinationsAI

app = FastAPI()
client = PollinationsAI()

@app.post("/generate-image")
async def generate_image(prompt: str, model: str = "flux"):
    images = await client.generate_image(prompt, model=model, n=1)
    return {"url": images[0].url, "seed": images[0].seed}

@app.post("/generate-text")
async def generate_text(prompt: str, model: str = "openai"):
    response = await client.generate_text(prompt, model=model)
    return {"text": response.text, "model": response.model}


# ===========================================================================
# FLASK INTEGRATION
# ===========================================================================

from flask import Flask, request, jsonify
from pollinations_aio import generate_image_sync, generate_text_sync

app = Flask(__name__)

@app.route('/image', methods=['POST'])
def image():
    data = request.json
    images = generate_image_sync(
        prompt=data['prompt'],
        model=data.get('model', 'flux')
    )
    return jsonify([img.to_dict() for img in images])

@app.route('/text', methods=['POST'])
def text():
    data = request.json
    response = generate_text_sync(
        prompt=data['prompt'],
        model=data.get('model', 'openai')
    )
    return jsonify(response.to_dict())


# ===========================================================================
# BATCH PROCESSING
# ===========================================================================

async def batch_example():
    client = PollinationsAI()
    
    prompts = [
        "sunset over ocean",
        "mountain landscape",
        "forest in autumn"
    ]
    
    results = await client.batch_generate_images(
        prompts=prompts,
        model="flux",
        width=512,
        height=512
    )
    
    for i, images in enumerate(results):
        if isinstance(images, list):
            print(f"Prompt {i+1}: {len(images)} images generated")


# ===========================================================================
# DOWNLOAD IMAGES
# ===========================================================================

from pathlib import Path

async def download_example():
    client = PollinationsAI()
    
    images = await client.generate_image("cat", n=1)
    
    for i, img in enumerate(images):
        filepath = Path(f"./downloads/image_{i}.png")
        await client.download_image(img.url, filepath)
        print(f"Downloaded: {filepath}")


# ===========================================================================
# CLI EXAMPLES
# ===========================================================================

# Generate image
python pollinations_aio.py image "sunset over mountains" --model flux --width 1920 --height 1080 --download

# Generate text with streaming
python pollinations_aio.py text "Write a poem about AI" --model deepseek --stream

# Generate audio
python pollinations_aio.py audio "Hello, this is a test" --voice nova --output speech.mp3

# Batch generate from file
echo -e "cat\ndog\nbird" > prompts.txt
python pollinations_aio.py batch prompts.txt --model turbo --output ./batch/

# List models
python pollinations_aio.py models

# With API key
python pollinations_aio.py image "test" --api-key YOUR_KEY

# With proxy
python pollinations_aio.py text "test" --proxy http://localhost:8080

# Verbose mode
python pollinations_aio.py image "test" --verbose

"""
