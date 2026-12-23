import io
import json
import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, call, patch
from urllib.error import HTTPError


def load_node():
    nodes = ModuleType("gameassetmake_test_nodes")
    nodes.__path__ = [str(Path(__file__).resolve().parents[1] / "nodes")]
    with patch.dict(sys.modules, {
        nodes.__name__: nodes,
        "folder_paths": Mock(),
        "requests": Mock(),
    }):
        node = import_module(f"{nodes.__name__}.unified_3d_node")
        return node, sys.modules[f"{nodes.__name__}.meshy_api"]


node, meshy = load_node()


def response(data, **headers):
    resp = io.BytesIO(json.dumps(data).encode("utf-8"))
    resp.headers = headers
    return resp


class MeshyV2Tests(unittest.TestCase):
    def test_node_creates_polls_and_downloads_requested_format(self):
        for selected_format in ("FBX", "GLB", "OBJ"):
            with self.subTest(selected_format=selected_format), tempfile.TemporaryDirectory() as tmp:
                img = Path(tmp, "prop.png")
                img.write_bytes(b"image")
                asset = {"id": "prop", "name": "Crate", "image_path": str(img), "include_texture": False}
                model_url = "https://assets.example/model"
                fmt = selected_format.lower()

                with (
                    patch.object(node.folder_paths, "get_output_directory", return_value=tmp),
                    patch.object(node.keystore, "get_key", side_effect=lambda key: "test-key" if key == "meshy" else ""),
                    patch.object(node, "download_file") as download,
                    patch.object(meshy.time, "sleep") as sleep,
                    patch.object(meshy.urllib.request, "urlopen", side_effect=[
                        response({"id": "task-id"}, **{"Retry-After": "2"}),
                        response({"status": "IN_PROGRESS", "output": None}, **{"Retry-After": "3"}),
                        response({"status": "SUCCEEDED", "output": {"model_urls": {fmt: model_url}}}),
                    ]) as urlopen,
                ):
                    result = node.Unified3DGeneratorNode().generate_3d_assets(
                        json.dumps([asset]), engine="meshy", output_format=selected_format,
                        default_topology="triangle", target_face_count=12000, dry_run_mock=False,
                    )

                create, *polls = (entry.args[0] for entry in urlopen.call_args_list)
                self.assertEqual(create.full_url, "https://api.meshy.ai/openapi/v2/image-to-3d")
                self.assertEqual(create.get_method(), "POST")
                self.assertEqual(json.loads(create.data), {
                    "image_url": "data:image/png;base64,aW1hZ2U=",
                    "ai_model": "latest",
                    "should_texture": True,
                    "texture_model": "meshy-7",
                    "enable_pbr": False,
                    "target_formats": [fmt],
                    "topology": "triangle",
                    "target_polycount": 12000,
                    "should_remesh": True,
                })
                for poll in polls:
                    self.assertEqual(poll.full_url, "https://api.meshy.ai/openapi/v2/tasks/task-id")
                    self.assertEqual(poll.get_method(), "GET")
                for req in [create, *polls]:
                    self.assertEqual(req.get_header("Authorization"), "Bearer test-key")
                    self.assertEqual(req.get_header("User-agent"), "ComfyUI-Geekatplay-GameAssetMake")
                self.assertEqual(sleep.call_args_list, [call(2), call(3)])
                model_path = str(Path(tmp, "3d_game_assets", f"prop_Crate.{fmt}"))
                download.assert_called_once_with(model_url, model_path)
                manifest, count = result["result"]
                self.assertEqual(count, 1)
                self.assertEqual(json.loads(manifest)[0]["generation_status"], "LIVE_SUCCESS")

    def test_missing_requested_artifact_does_not_download_glb_as_fbx(self):
        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp, "prop.png")
            img.touch()
            assets = json.dumps([{"image_path": str(img)}])
            with (
                patch.object(node.folder_paths, "get_output_directory", return_value=tmp),
                patch.object(node.keystore, "get_key", return_value=""),
                patch.object(node, "submit_meshy_image_to_3d", return_value=("task-id", 0)) as submit,
                patch.object(node, "poll_meshy_task", return_value={
                    "output": {"model_urls": {"glb": "https://assets.example/model.glb"}},
                }),
                patch.object(node, "download_file") as download,
            ):
                result = node.Unified3DGeneratorNode().generate_3d_assets(
                    assets, engine="meshy", dry_run_mock=False, meshy_api_key="entered-key",
                    remember_keys=False,
                )
            self.assertEqual(submit.call_args.args[0], "entered-key")
            self.assertTrue(submit.call_args.kwargs["enable_pbr"])
            self.assertEqual(json.loads(result["result"][0])[0]["generation_status"], "FAILED_NO_URL")
            download.assert_not_called()

    def test_failed_task_surfaces_v2_task_error(self):
        with patch.object(meshy.urllib.request, "urlopen", return_value=response({
            "status": "FAILED",
            "task_error": {"code": "invalid_image", "message": "Invalid image"},
        })):
            with self.assertRaisesRegex(RuntimeError, "task-id FAILED: Invalid image"):
                meshy.poll_meshy_task("test-key", "task-id")

    def test_permanent_polling_error_is_not_retried(self):
        error = HTTPError("", 401, "Unauthorized", {}, io.BytesIO(b'{"message":"Invalid API key"}'))
        with patch.object(meshy.urllib.request, "urlopen", side_effect=error) as urlopen:
            with self.assertRaisesRegex(RuntimeError, "Meshy HTTP 401: .*Invalid API key"):
                meshy.poll_meshy_task("test-key", "task-id")
            urlopen.assert_called_once()

    def test_rate_limited_poll_honors_retry_after(self):
        error = HTTPError("", 429, "Rate limited", {"Retry-After": "7"}, None)
        done = {"status": "SUCCEEDED", "output": {}}
        with (
            patch.object(meshy.urllib.request, "urlopen", side_effect=[error, response(done)]),
            patch.object(meshy.time, "sleep") as sleep,
        ):
            self.assertEqual(meshy.poll_meshy_task("test-key", "task-id"), done)
            sleep.assert_called_once_with(7)


if __name__ == "__main__":
    unittest.main()
