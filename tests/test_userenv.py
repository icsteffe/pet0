"""Ported from SAC0 (tests/utils/test_userenv.py), with the PETS_ prefix."""

import re
import tempfile
import unittest
from pathlib import Path

from scripts import compute
from sunnynui.utils import userenv

TEMPLATE = userenv.REPO / ".userenv.template"


def write(text):
    tmp = tempfile.NamedTemporaryFile("w", suffix=".userenv", delete=False)
    tmp.write(text)
    tmp.close()
    return Path(tmp.name)


class TestSettings(unittest.TestCase):
    def test_parse_skips_comments_and_strips_quotes(self):
        text = '# c\nA=1\n\nB = "two"  # note\nnot a line\n'
        self.assertEqual(userenv.parse(text), {"A": "1", "B": "two"})

    def test_environment_then_file_then_default(self):
        path = write("PETS_COMPUTE=local\n")
        self.assertEqual(userenv.get("PETS_COMPUTE", path, {}), "local")
        env = {"PETS_COMPUTE": "gpuhub"}
        self.assertEqual(userenv.get("PETS_COMPUTE", path, env), "gpuhub")
        missing = path.with_name("missing.userenv")
        self.assertEqual(userenv.get("PETS_DOCKER_TORCH", missing, {}), "cpu")

    def test_rejects_values_outside_the_choices(self):
        path = write("PETS_COMPUTE=cloud\n")
        with self.assertRaisesRegex(ValueError, "PETS_COMPUTE=cloud"):
            userenv.get("PETS_COMPUTE", path, {})

    def test_place_and_its_device(self):
        path = write("PETS_DEVICE_GPUHUB=cuda\nPETS_DEVICE_DOCKER=cpu\n")
        gpuhub = {"PETS_PLACE": "gpuhub"}
        self.assertEqual(userenv.place(gpuhub), "gpuhub")
        self.assertEqual(userenv.device_setting(path, gpuhub), "cuda")
        docker_env = {"PETS_PLACE": "docker"}
        self.assertEqual(userenv.device_setting(path, docker_env), "cpu")
        override = {"PETS_PLACE": "docker", "PETS_DEVICE": "mps"}
        self.assertEqual(userenv.device_setting(path, override), "mps")

    def test_default_device_keeps_the_script_default_for_auto(self):
        path = write("PETS_DEVICE_LOCAL=auto\nPETS_DEVICE_GPUHUB=cuda\n")
        local = {"PETS_PLACE": "local"}
        self.assertEqual(userenv.default_device(("mps", "cuda"), "mps", path, local), "mps")
        hub = {"PETS_PLACE": "gpuhub"}
        self.assertEqual(userenv.default_device(("mps", "cuda"), "mps", path, hub), "cuda")


class TestTemplate(unittest.TestCase):
    """Both setups of the template are valid once active."""

    def options(self):
        text = TEMPLATE.read_text()
        second = re.sub(r"(?m)^# (PETS_\w+=)", r"\1", text.split("Option 2")[1])
        return userenv.parse(text), {**userenv.parse(text), **userenv.parse(second)}

    def test_both_options_are_valid(self):
        first, second = self.options()
        self.assertEqual(first["PETS_COMPUTE"], "gpuhub")
        self.assertEqual(second["PETS_COMPUTE"], "local")
        for conf in (first, second):
            for key, allowed in userenv.CHOICES.items():
                self.assertIn(conf[key], allowed, key)


class TestDevice(unittest.TestCase):
    def test_explicit_device_is_used_or_refused(self):
        import os

        torch = __import__("pytest").importorskip("torch")
        device = userenv.device

        old = os.environ.get("PETS_DEVICE")
        try:
            os.environ["PETS_DEVICE"] = "cpu"
            self.assertEqual(device().type, "cpu")
            if not torch.cuda.is_available():
                os.environ["PETS_DEVICE"] = "cuda"
                with self.assertRaisesRegex(RuntimeError, "not available"):
                    device()
        finally:
            if old is None:
                os.environ.pop("PETS_DEVICE", None)
            else:
                os.environ["PETS_DEVICE"] = old


class TestCompute(unittest.TestCase):
    def test_local_runs_the_command_itself(self):
        self.assertEqual(compute.plan(["python", "-V"], "local", ["x"]), [["python", "-V"]])

    def test_gpuhub_runs_then_pulls(self):
        steps = compute.plan(["python", "-V"], "gpuhub", ["outputs/runs"])
        self.assertEqual(steps[0][-4:], ["run", "--", "python", "-V"])
        self.assertEqual(steps[1][-2:], ["pull", "outputs/runs"])
