"""LM Studio Configuration - OpenAI Compatible API"""
import os
import sys
import json
import glob
from typing import Dict, List, Optional, Any

class LMStudioConfig:
    """LM Studio Configuration for OpenAI Compatible API"""
    DEFAULT_URL = "http://127.0.0.1:1234"

    def __init__(self):
        self.base_url = os.getenv("LM_STUDIO_URL", self.DEFAULT_URL)
        self.api_key = os.getenv("LM_STUDIO_API_KEY", "")
        self.lmstudio_home = self._get_lmstudio_home()
        self.model_root = self._get_model_root()
        self.cli_path = self._get_cli_path()
        self.presets_dir = self._get_presets_dir()

    def _get_user_home(self) -> str:
        return os.path.expanduser("~")

    def _get_lmstudio_home(self) -> str:
        env_home = os.getenv("LM_STUDIO_HOME")
        if env_home:
            return os.path.expanduser(env_home)
        
        home = self._get_user_home()
        
        if sys.platform == "darwin":
            mac_path = os.path.join(home, "Library", "Application Support", "LM Studio")
            if os.path.exists(mac_path):
                return mac_path
        
        return os.path.join(home, ".lmstudio")

    def _get_presets_dir(self) -> str:
        """Get config-presets directory"""
        return os.path.join(self.lmstudio_home, "config-presets")

    def _get_cli_path(self) -> str:
        env_cli = os.getenv("LM_STUDIO_CLI_PATH")
        if env_cli and os.path.exists(env_cli):
            return env_cli
        
        bin_dir = os.path.join(self.lmstudio_home, "bin")
        cli_name = "lms.exe" if sys.platform == "win32" else "lms"
        auto_path = os.path.join(bin_dir, cli_name)
        
        if os.path.exists(auto_path):
            return auto_path
        
        common_paths = []
        if sys.platform == "win32":
            local_app_data = os.environ.get("LOCALAPPDATA", "")
            common_paths = [
                os.path.join(local_app_data, "LM Studio", "lms.exe"),
                r"C:\Program Files\LM Studio\lms.exe",
            ]
        elif sys.platform == "darwin":
            home = self._get_user_home()
            common_paths = [
                "/Applications/LM Studio.app/Contents/MacOS/lms",
                os.path.join(home, "Applications", "LM Studio.app", "Contents", "MacOS", "lms"),
            ]
        else:
            common_paths = [
                "/usr/local/bin/lms",
                "/usr/bin/lms",
            ]
        
        for path in common_paths:
            if os.path.exists(path):
                return path
        
        return cli_name

    def _get_model_root(self) -> str:
        env_path = os.getenv("LM_STUDIO_MODEL_ROOT")
        if env_path:
            return os.path.expanduser(os.path.expandvars(env_path))
        
        settings_path = os.path.join(self.lmstudio_home, "settings.json")
        if os.path.exists(settings_path):
            try:
                with open(settings_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if "downloadsFolder" in data:
                        expanded = os.path.expandvars(os.path.expanduser(data["downloadsFolder"]))
                        return os.path.join(expanded, "models")
            except:
                pass
        
        return os.path.join(self.lmstudio_home, "models")

    def scan_presets(self) -> List[str]:
        """Scan available preset files"""
        presets = []
        if os.path.exists(self.presets_dir):
            pattern = os.path.join(self.presets_dir, "*.preset.json")
            files = glob.glob(pattern)
            presets = [os.path.basename(f).replace(".preset.json", "") for f in files]
        return sorted(presets) if presets else ["default"]

    def load_preset(self, preset_name: str) -> Dict[str, Any]:
        """Load preset configuration from file"""
        if preset_name == "default" or not preset_name:
            return {}
        
        preset_path = os.path.join(self.presets_dir, f"{preset_name}.preset.json")
        if not os.path.exists(preset_path):
            return {}
        
        try:
            with open(preset_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            result = {}
            fields = data.get("operation", {}).get("fields", [])
            
            for field in fields:
                key = field.get("key", "")
                value = field.get("value")
                
                # Handle checked/value structure
                if isinstance(value, dict) and "value" in value:
                    value = value["value"]
                
                # Map LM Studio keys to standard keys
                if key == "llm.prediction.topKSampling":
                    result["top_k"] = value
                elif key == "llm.prediction.topPSampling":
                    result["top_p"] = value
                elif key == "llm.prediction.repeatPenalty":
                    result["repetition_penalty"] = value
                elif key == "llm.prediction.temperature":
                    result["temperature"] = value
                elif key == "llm.prediction.maxPredictedTokens":
                    result["max_tokens"] = value
                elif key == "llm.prediction.systemPrompt":
                    result["system_prompt_template"] = value
                elif key == "llm.prediction.contextOverflowPolicy":
                    result["context_overflow_policy"] = value
            
            return result
        except Exception as e:
            print(f"Error loading preset {preset_name}: {e}")
            return {}

    @property
    def chat_url(self):
        """OpenAI Compatible Chat Endpoint"""
        return f"{self.base_url}/v1/chat/completions"

    @property
    def models_url(self):
        """OpenAI Compatible Models Endpoint"""
        return f"{self.base_url}/v1/models"

global_config = LMStudioConfig()