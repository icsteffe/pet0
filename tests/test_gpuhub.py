"""Ported from SAC0 (tests/utils/test_gpuhub.py), paths adapted to pets0/code."""

import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import httpx

from scripts import gpuhub

NOW = time.strptime("2026-10-18 15:30:12", "%Y-%m-%d %H:%M:%S")


class TestGpuhub(unittest.TestCase):
    def test_plan_sync_uploads_changed_and_deletes_removed(self):
        current = {"a.py": "1", "b.py": "2", "new.py": "3"}
        manifest = {"a.py": "1", "b.py": "old", "gone.py": "4"}
        upload, delete = gpuhub.plan_sync(current, manifest)
        self.assertEqual(upload, ["b.py", "new.py"])
        self.assertEqual(delete, ["gone.py"])

    def test_remote_path_maps_the_repo_to_pets0_code(self):
        with tempfile.TemporaryDirectory() as ws:
            local = Path(ws) / "outputs" / "x.json"
            self.assertEqual(gpuhub.remote_path(local, ws), "pets0/code/outputs/x.json")
            with self.assertRaises(gpuhub.HubError):
                gpuhub.remote_path(Path(ws).parent / "elsewhere", ws)

    def test_hidden_paths_are_moved_into_place(self):
        self.assertTrue(gpuhub.is_hidden("pets0/code/.env"))
        self.assertTrue(gpuhub.is_hidden("pets0/code/.github/ci.yml"))
        self.assertFalse(gpuhub.is_hidden("pets0/code/src/x.py"))
        script = gpuhub.move_script(
            [("pets0/gpuhub-staging/0", "pets0/code/.github/ci.yml")],
            ["pets0/code/.old"],
        )
        self.assertEqual(
            script.splitlines(),
            [
                "set -e",
                "mkdir -p pets0/code/.github"
                " && mv -f pets0/gpuhub-staging/0 pets0/code/.github/ci.yml",
                "rm -f pets0/code/.old",
            ],
        )

    @unittest.skipIf(sys.platform == "win32", "symlinks need extra privileges on Windows")
    def test_push_preserves_subset_paths_when_images_are_symlinks(self):
        with tempfile.TemporaryDirectory() as ws:
            source = Path(ws).resolve() / "full" / "hold.jpg"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"image")
            subset = source.parent.parent / "subset"
            subset.mkdir()
            image = subset / source.name
            image.symlink_to(source)
            mapper = gpuhub.remote_path
            with (
                mock.patch.object(gpuhub, "Uploader") as uploader,
                mock.patch.object(gpuhub, "remote_path", side_effect=lambda p: mapper(p, ws)),
            ):
                gpuhub.push(mock.Mock(), subset)
            uploader.return_value.upload.assert_called_once_with(
                image, "pets0/code/subset/hold.jpg"
            )
            uploader.return_value.finish.assert_called_once()

    def test_job_name_uses_module_or_script(self):
        argv = ["python", "-m", "scripts.train_hold_classifier", "--folds", "5"]
        self.assertEqual(gpuhub.job_name(argv, NOW), "20261018-153012-train_hold_classifier")
        self.assertEqual(
            gpuhub.job_name(["python experiments/e05/sam.py | tee x"], NOW),
            "20261018-153012-sam",
        )
        self.assertEqual(gpuhub.job_name(["nvidia-smi"], NOW), "20261018-153012-nvidia_smi")

    def test_shell_command_quotes_words_but_keeps_a_line(self):
        self.assertEqual(
            gpuhub.shell_command(["python", "-c", "print('a b')"]),
            "python -c 'print('\"'\"'a b'\"'\"')'",
        )
        self.assertEqual(gpuhub.shell_command(["a && b"]), "a && b")

    def test_job_script_records_pid_and_exit(self):
        script = gpuhub.job_script("j1", "python -m scripts.segment_wall")
        self.assertIn('JOB="$ROOT/pets0/jobs/j1"', script)
        self.assertIn('echo "$$" > "$JOB/pid"', script)
        self.assertIn("eval 'python -m scripts.segment_wall'\ncode=$?", script)
        self.assertIn('echo "$code" > "$JOB/exit"', script)

    def test_job_exports_deadline_from_server_start_not_job_start(self):
        script = gpuhub.job_script("j1", "python train.py", "2026-10-25T17:01:58Z")
        self.assertIn("export GPUHUB_SERVER_DEADLINE=2026-10-26T17:01:58+00:00", script)

    @unittest.skipUnless(shutil.which("bash"), "needs bash")
    @unittest.skipIf(sys.platform == "win32", "WSL bash keeps the temp dir locked on Windows")
    def test_a_syntax_error_in_the_command_still_records_the_exit(self):
        with tempfile.TemporaryDirectory() as root:
            job = Path(root) / "pets0" / "jobs" / "j1"
            job.mkdir(parents=True)
            (Path(root) / "pets0" / "code").mkdir()
            # Bytes, so Windows does not turn the line ends into CRLF bash rejects.
            script = gpuhub.job_script("j1", "echo <token>")
            (job / "job.sh").write_bytes(script.encode())
            # Launched like run() does. Relative paths and $PWD, because on Windows
            # "bash" may be WSL, which knows no C:/ paths.
            run = subprocess.run(
                ["bash", "-c", 'bash pets0/jobs/j1/job.sh "$PWD"'],
                cwd=root,
                capture_output=True,
                timeout=60,
            )
            self.assertTrue((job / "exit").exists(), run.stderr)
            self.assertEqual((job / "exit").read_text().strip(), "2")

    def test_job_threads_follow_the_cpu_quota(self):
        script = gpuhub.job_script("j1", "true")
        self.assertIn('THREADS="${OMP_NUM_THREADS:-$(nproc)}"', script)
        self.assertIn('OMP_NUM_THREADS="$THREADS"', script)

    @unittest.skipUnless(shutil.which("bash"), "needs bash")
    @unittest.skipIf(sys.platform == "win32", "WSL bash keeps the temp dir locked on Windows")
    def test_job_script_is_valid_bash(self):
        script = gpuhub.job_script("j1", "python -m scripts.segment_wall")
        check = subprocess.run(["bash", "-n", "-c", script], capture_output=True)
        self.assertEqual(check.returncode, 0, check.stderr)

    @unittest.skipUnless(shutil.which("bash"), "needs bash")
    @unittest.skipIf(sys.platform == "win32", "WSL bash keeps the temp dir locked on Windows")
    def test_shell_line_is_valid_bash_with_a_background_command(self):
        line = gpuhub.shell_line("sleep 1 > log 2>&1 < /dev/null &")
        check = subprocess.run(["bash", "-n", "-c", line], capture_output=True)
        self.assertEqual(check.returncode, 0, check.stderr)

    def hub_with(self, handler):
        hub = gpuhub.Hub("https://hub.test", "tok")
        hub.http._transport = httpx.MockTransport(handler)
        hub._user = {"name": "me"}
        return hub

    @mock.patch("scripts.gpuhub.time.sleep")
    def test_reads_retry_dropped_connections(self, _sleep):
        calls = []

        def handler(request):
            calls.append(request.method)
            if len(calls) < 3:
                raise httpx.RemoteProtocolError("Server disconnected")
            return httpx.Response(200, content=b"log line\n")

        hub = self.hub_with(handler)
        self.assertEqual(hub.read("pets0/jobs/j1/log"), b"log line\n")
        self.assertEqual(len(calls), 3)

    @mock.patch("scripts.gpuhub.time.sleep")
    def test_uploads_are_not_retried(self, _sleep):
        calls = []

        def handler(request):
            calls.append(request.method)
            raise httpx.RemoteProtocolError("Server disconnected")

        hub = self.hub_with(handler)
        with self.assertRaises(httpx.RemoteProtocolError):
            hub.put_text("pets0/x.txt", "x")
        self.assertEqual(calls, ["PUT"])

    @mock.patch("scripts.gpuhub.time.sleep")
    def test_large_download_retries_only_the_failed_range(self, _sleep):
        payload = b"a complete checkpoint"
        ranges = []

        def handler(request):
            if "/api/contents/" in request.url.path:
                # Jupyter reports a symlink's length rather than its target's.
                return httpx.Response(200, json={"type": "file", "size": 3})
            if request.method == "HEAD":
                return httpx.Response(200, headers={"Content-Length": str(len(payload))})
            requested = request.headers["Range"]
            ranges.append(requested)
            if len(ranges) == 2:
                raise httpx.RemoteProtocolError("Server disconnected")
            start, end = map(int, requested.removeprefix("bytes=").split("-"))
            return httpx.Response(
                206,
                headers={"Content-Range": f"bytes {start}-{end}/{len(payload)}"},
                content=payload[start : end + 1],
            )

        hub = self.hub_with(handler)
        with (
            tempfile.TemporaryDirectory() as folder,
            mock.patch.object(gpuhub, "CHUNK", 8),
        ):
            target = Path(folder) / "checkpoint.pth"
            hub.download("pets0/checkpoint.pth", target)
            self.assertEqual(target.read_bytes(), payload)
            self.assertEqual(list(Path(folder).iterdir()), [target])
        self.assertEqual(ranges, ["bytes=0-7", "bytes=8-15", "bytes=8-15", "bytes=16-20"])

    def test_walk_does_not_download_file_content_while_listing(self):
        def handler(request):
            self.assertEqual(request.url.params["content"], "0")
            return httpx.Response(200, json={"type": "file", "size": 1000000000})

        hub = self.hub_with(handler)
        self.assertEqual(hub.walk("pets0/large.pth"), ["pets0/large.pth"])

    def test_invalid_download_keeps_existing_file(self):
        def handler(request):
            if "/api/contents/" in request.url.path:
                return httpx.Response(200, json={"type": "file", "size": 100})
            if request.method == "HEAD":
                return httpx.Response(200, headers={"Content-Length": "100"})
            return httpx.Response(206, content=b"truncated")

        hub = self.hub_with(handler)
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "checkpoint.pth"
            target.write_bytes(b"previous checkpoint")
            with self.assertRaises(gpuhub.HubError):
                hub.download("pets0/checkpoint.pth", target)
            self.assertEqual(target.read_bytes(), b"previous checkpoint")
            self.assertEqual(list(Path(folder).iterdir()), [target])

    def test_shell_output_ignores_the_echoed_line(self):
        echoed = "\x1b[?2004h$ echo PETS0_BEGIN; ls; echo PETS0_DONE_$?\r\n"
        self.assertIsNone(gpuhub.shell_output(echoed))
        done = echoed + "PETS0_BEGIN\r\nfile1\r\nfile2\r\nPETS0_DONE_2\r\n$ "
        self.assertEqual(gpuhub.shell_output(done), ("file1\nfile2", 2))


if __name__ == "__main__":
    unittest.main()
