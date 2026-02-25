"""LM Studio Nodes - OpenAI Compatible API Version"""
import os
import json
import time
import subprocess
import urllib.request
import base64
from typing import List, Dict, Any, Optional
from io import BytesIO
from PIL import Image
import numpy as np
from .config import global_config

_loaded_models: Dict[str, Dict] = {}
_keep_in_memory: set = set()


def _run_cli(args: list, timeout: int = 30) -> tuple:
    try:
        result = subprocess.run(
            [global_config.cli_path] + args,
            capture_output=True, text=True, timeout=timeout,
            encoding='utf-8', errors='ignore'
        )
        return result.returncode == 0, result.stdout
    except Exception:
        return False, ""


def _server_status() -> bool:
    try:
        req = urllib.request.Request(
            global_config.models_url,
            headers={"Content-Type": "application/json"}, method="GET"
        )
        with urllib.request.urlopen(req, timeout=5):
            return True
    except Exception:
        return False


def _get_llm_models() -> List[Dict[str, Any]]:
    success, stdout = _run_cli(["ls", "--json"])
    if success and stdout:
        try:
            return [m for m in json.loads(stdout) if m.get("type") == "llm"]
        except Exception:
            pass
    return []


def _scan_local_models() -> List[str]:
    models = []
    if os.path.exists(global_config.model_root):
        for root, _, files in os.walk(global_config.model_root):
            for file in files:
                if file.endswith('.gguf'):
                    rel_path = os.path.relpath(root, global_config.model_root)
                    models.append(os.path.join("models", rel_path, file))
    return sorted(models)


def _img_to_base64(image) -> str:
    img_array = (image[0].cpu().numpy() * 255).clip(0, 255).astype('uint8')
    pil_img = Image.fromarray(img_array)
    if max(pil_img.size) > 1024:
        pil_img.thumbnail((1024, 1024), Image.LANCZOS)
    buffered = BytesIO()
    pil_img.save(buffered, format="JPEG", quality=85)
    return base64.b64encode(buffered.getvalue()).decode()


class LMStudioModelParams:
    @classmethod
    def INPUT_TYPES(cls):
        presets = global_config.scan_presets()
        return {
            "required": {"preset": (presets, {"default": presets[0] if presets else "default"})},
            "optional": {
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.1}),
                "top_k": ("INT", {"default": 40, "min": 0, "max": 100, "step": 1}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01}),
                "repetition_penalty": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01}),
                "max_tokens": ("INT", {"default": 2048, "min": 1, "max": 8192, "step": 64}),
                "use_preset_values": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("LMSTUDIO_PARAMS",)
    RETURN_NAMES = ("params",)
    FUNCTION = "get_params"
    CATEGORY = "LM Studio"

    def get_params(self, preset: str, temperature: float = 0.7, top_k: int = 40,
                   top_p: float = 0.9, repetition_penalty: float = 1.05,
                   max_tokens: int = 2048, use_preset_values: bool = False):
        preset_params = global_config.load_preset(preset)
        
        if use_preset_values and preset_params:
            result = {k: preset_params.get(k, v) for k, v in [
                ("temperature", temperature), ("top_k", top_k), ("top_p", top_p),
                ("repetition_penalty", repetition_penalty), ("max_tokens", max_tokens)
            ]}
        else:
            result = {
                "temperature": temperature, "top_k": top_k, "top_p": top_p,
                "repetition_penalty": repetition_penalty, "max_tokens": max_tokens
            }
        
        result["system_prompt_template"] = preset_params.get("system_prompt_template", "")
        return (result,)


class LMStudioLoader:
    @classmethod
    def INPUT_TYPES(cls):
        llm_models = _get_llm_models()
        model_names = [m.get("name", m.get("path", "")) for m in llm_models if m.get("name") or m.get("path")]
        if not model_names:
            model_names = _scan_local_models() or ["Type model ID manually"]
        
        return {
            "required": {
                "model_id": (model_names if len(model_names) <= 20 else "STRING", 
                           {"default": model_names[0] if model_names else ""}),
                "auto_load": ("BOOLEAN", {"default": False}),
                "keep_in_memory": ("BOOLEAN", {"default": False})
            }
        }

    RETURN_TYPES = ("LMSTUDIO_MODEL", "STRING", "BOOLEAN")
    RETURN_NAMES = ("model_config", "model_id", "loaded")
    FUNCTION = "load_model"
    CATEGORY = "LM Studio"

    def load_model(self, model_id: str, auto_load: bool, keep_in_memory: bool, params: dict = None):
        global _keep_in_memory
        
        if keep_in_memory:
            _keep_in_memory.add(model_id)
        else:
            _keep_in_memory.discard(model_id)
        
        server_ready = _server_status()
        loaded = False
        
        if auto_load:
            if server_ready:
                loaded, _ = _run_cli(["load", model_id], timeout=180)[0]
            else:
                try:
                    kwargs = {"creationflags": subprocess.CREATE_NEW_CONSOLE} if os.name == "nt" else {}
                    subprocess.Popen([global_config.cli_path, "server", "start"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kwargs)
                    for _ in range(10):
                        time.sleep(1)
                        if _server_status():
                            loaded, _ = _run_cli(["load", model_id], timeout=180)[0]
                            break
                except Exception as e:
                    print(f"❌ Failed to start server: {e}")
        else:
            loaded = server_ready
        
        status = "✅" if loaded else "⚠️"
        print(f"{status} Model {'loaded' if loaded else 'not loaded'}: {model_id}")
        
        config = {"id": model_id, "loaded": loaded, "keep_in_memory": keep_in_memory,
                 "api_url": global_config.chat_url}
        
        if params:
            config.update({
                "temperature": params.get("temperature", 0.7),
                "max_tokens": params.get("max_tokens", 2048),
                "top_k": params.get("top_k", 40),
                "top_p": params.get("top_p", 0.9),
                "repetition_penalty": params.get("repetition_penalty", 1.0),
                "system_prompt_template": params.get("system_prompt_template", ""),
            })
        
        _loaded_models[model_id] = {"config": config, "timestamp": time.time()}
        return (config, model_id, loaded)


class LMStudioChat:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("LMSTUDIO_MODEL",),
                "prompt": ("STRING", {"multiline": True, "default": "Hello"})
            },
            "optional": {
                "system_prompt": ("STRING", {"multiline": True, "default": ""}),
                "unload_after_chat": ("BOOLEAN", {"default": True}),
                "params": ("LMSTUDIO_PARAMS",),
            }
        }

    RETURN_TYPES = ("STRING", "JSON")
    RETURN_NAMES = ("response", "raw_json")
    FUNCTION = "chat"
    CATEGORY = "LM Studio"

    def _get_params(self, model: dict, params: Optional[dict]) -> dict:
        defaults = {"temperature": 0.7, "max_tokens": 2048, "top_k": 40, "top_p": 0.9, "repetition_penalty": 1.0}
        result = {k: model.get(k, v) for k, v in defaults.items()}
        if params:
            result.update({k: params.get(k, result[k]) for k in defaults})
        return result

    def _resolve_prompt(self, model: dict, prompt: str, system_input: str, params: Optional[dict]) -> tuple:
        system = system_input.strip() or (params.get("system_prompt", "") if params else "")
        template = model.get("system_prompt_template", "") or (params.get("system_prompt_template", "") if params else "")
        
        if template and "{source_text}" in template:
            return template.replace("{source_text}", prompt), ""
        return system, prompt

    def _send(self, model: dict, messages: List[Dict], params: dict) -> tuple:
        payload = {"model": model["id"], "messages": messages, "stream": False, **params}
        req = urllib.request.Request(
            model.get("api_url", global_config.chat_url),
            data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode())
            return data["choices"][0]["message"]["content"], data

    def _unload(self, model: dict):
        if model.get("keep_in_memory") or model["id"] in _keep_in_memory:
            return
        model_id = model["id"]
        success, stdout = _run_cli(["ps", "--json"])
        if success and stdout:
            for m in json.loads(stdout):
                if m.get("identifier") in model_id.lower():
                    model_id = m.get("identifier")
                    _run_cli(["unload", model_id], timeout=60)    

    def chat(self, model: dict, prompt: str, system_prompt: str = "", 
             unload_after_chat: bool = True, params: dict = None):
        if not _server_status():
            return ("Error: Server not running", "{}")
        
        final_params = self._get_params(model, params)
        system, user_prompt = self._resolve_prompt(model, prompt, system_prompt, params)
        
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        if user_prompt:
            messages.append({"role": "user", "content": user_prompt})
        
        try:
            text, data = self._send(model, messages, final_params)
            if unload_after_chat:
                self._unload(model)
            return (text, json.dumps(data, ensure_ascii=False, indent=2))
        except Exception as e:
            return (f"API error: {str(e)}", "{}")


class LMStudioVision(LMStudioChat):
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("LMSTUDIO_MODEL",),
                "image": ("IMAGE",),
                "prompt": ("STRING", {"multiline": True, "default": "Describe this image"})
            },
            "optional": {
                "system_prompt": ("STRING", {"multiline": True, "default": ""}),
                "unload_after_chat": ("BOOLEAN", {"default": True}),
                "params": ("LMSTUDIO_PARAMS",),
            }
        }

    RETURN_NAMES = ("description", "raw_json")
    FUNCTION = "execute"

    def execute(self, model: dict, image, prompt: str, system_prompt: str = "", 
                unload_after_chat: bool = True, params: dict = None):
        if not _server_status():
            return ("Error: Server not running", "{}")
        
        final_params = self._get_params(model, params)
        system, user_prompt = self._resolve_prompt(model, prompt, system_prompt, params)
        
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        
        content = []
        if user_prompt:
            content.append({"type": "text", "text": user_prompt})
        
        try:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{_img_to_base64(image)}"}
            })
        except Exception:
            pass
        
        if content:
            messages.append({"role": "user", "content": content})
        
        try:
            text, data = self._send(model, messages, final_params)
            if unload_after_chat:
                self._unload(model)
            return (text, json.dumps(data, ensure_ascii=False, indent=2))
        except Exception as e:
            return (f"API error: {str(e)}", "{}")


NODE_CLASS_MAPPINGS = {
    "LMStudioModelParams": LMStudioModelParams,
    "LMStudioLoader": LMStudioLoader,
    "LMStudioChat": LMStudioChat,
    "LMStudioVision": LMStudioVision
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LMStudioModelParams": "⚙️ LM Studio Model Params",
    "LMStudioLoader": "Ⓜ️ LM Studio Loader",
    "LMStudioChat": "💬 LM Studio Chat",
    "LMStudioVision": "🖼️ LM Studio Vision"
}