from pathlib import Path
import os
import json

LOCALE_DIR = Path(__file__).parent.parent / "locale"

def load_translations():
    translations = {}
    for locale in os.listdir(LOCALE_DIR):
        locale_path = LOCALE_DIR / locale
        if locale_path.is_dir():
            translations[locale] = {}
            for file in os.listdir(locale_path):
                if file.endswith(".json"):
                    module_name = file.replace(".json", "")
                    with open(locale_path / file, "r", encoding="utf-8") as f:
                        translations[locale][module_name] = json.load(f)
    return translations
