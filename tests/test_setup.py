"""Smoke tests verifying the ReviewSense AI project setup and configuration."""

import importlib
import unittest

import app
from config import settings


class TestProjectSetup(unittest.TestCase):
    """Verify configuration, package imports, directory layout, and entry point."""

    def test_supported_languages(self) -> None:
        self.assertEqual(settings.SUPPORTED_LANGUAGES, ("en", "ms", "mixed"))

    def test_required_directories_exist(self) -> None:
        missing = app.check_project_directories()
        self.assertEqual(missing, [], f"Missing required directories: {missing}")

    def test_core_packages_importable(self) -> None:
        packages = (
            "config",
            "config.settings",
            "src",
            "src.data",
            "src.data.schema",
            "src.data.tagging",
            "src.data.pipeline",
            "src.preprocessing",
            "src.preprocessing.cleaner",
            "src.preprocessing.normalizer",
            "src.preprocessing.language_id",
            "src.preprocessing.eda",
            "src.nlp",
            "src.nlp.analyzer",
            "src.models",
            "src.models.classical",
            "src.models.evaluation",
            "src.ui",
            "src.ui.batch",
            "src.ui.state",
            "src.ui.charts",
            "src.ui.components",
            "src.ui.dashboard",
            "src.nlp.aspect_sentiment",
            "src.nlp.assistant_engine",
            "src.utils",
        )
        for package_name in packages:
            with self.subTest(package=package_name):
                module = importlib.import_module(package_name)
                self.assertIsNotNone(module)

    def test_app_entry_point_succeeds(self) -> None:
        exit_code = app.main()
        self.assertEqual(exit_code, 0)


if __name__ == "__main__":
    unittest.main()
