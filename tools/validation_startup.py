"""CPU harness: import the actual endpoint without the GPU server import graph."""

import argparse
import importlib.util
import json
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import msgspec
import psutil
import requests

BASELINE = "141f199732082a40ec9bad308cc72bae2d2bf2e9"


def module(name, **attributes):
    result = types.ModuleType(name)
    result.__dict__.update(attributes)
    return result


class ServerArgs(msgspec.Struct):
    host: str = "127.0.0.1"
    port: int = 30000

    def resolve_once(self):
        pass


def terminate_owned_tree(pid):
    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    children = parent.children(recursive=True)
    for process in reversed(children + [parent]):
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(children + [parent], timeout=5)
    if alive:
        raise RuntimeError(f"Owned process cleanup failed: {[p.pid for p in alive]}")


def load_endpoint(repo, revision=None):
    name = "sglang.benchmark.endpoint"
    path = repo / "python" / "sglang" / "benchmark" / "endpoint.py"
    stubs = {
        "sglang": module("sglang", __path__=[]),
        "sglang.benchmark": module("sglang.benchmark", __path__=[]),
        "sglang.srt": module("sglang.srt", __path__=[]),
        "sglang.srt.entrypoints": module("sglang.srt.entrypoints", __path__=[]),
        "sglang.srt.entrypoints.http_server": module(
            "sglang.srt.entrypoints.http_server", launch_server=lambda args: None
        ),
        "sglang.srt.server_args": module(
            "sglang.srt.server_args", ServerArgs=ServerArgs
        ),
        "sglang.srt.utils": module(
            "sglang.srt.utils", kill_process_tree=terminate_owned_tree, __path__=[]
        ),
        "sglang.srt.utils.network": module(
            "sglang.srt.utils.network",
            resolve_base_url=lambda base, host, port: f"http://{host}:{port}",
        ),
        "sglang.test": module("sglang.test", __path__=[]),
        "sglang.test.ci": module("sglang.test.ci", __path__=[]),
        "sglang.test.ci.ci_register": module(
            "sglang.test.ci.ci_register", register_cpu_ci=lambda **kwargs: None
        ),
        "sglang.test.test_utils": module(
            "sglang.test.test_utils", CustomTestCase=unittest.TestCase
        ),
    }
    if sys.platform != "win32":
        stubs["sglang.srt.runtime_context"] = module(
            "sglang.srt.runtime_context", get_parallel=lambda: None
        )
    spec = importlib.util.spec_from_file_location(name, path)
    endpoint = importlib.util.module_from_spec(spec)
    if revision:
        source = subprocess.check_output(
            ["git", "-C", str(repo), "show", f"{revision}:python/sglang/benchmark/endpoint.py"],
            text=True,
        )
    else:
        source = path.read_text(encoding="utf-8")
    with patch.dict(sys.modules, {**stubs, name: endpoint}):
        if sys.platform != "win32":
            process_path = repo / "python" / "sglang" / "srt" / "utils" / "process.py"
            process_spec = importlib.util.spec_from_file_location(
                "sglang.srt.utils.process", process_path
            )
            process_helpers = importlib.util.module_from_spec(process_spec)
            process_spec.loader.exec_module(process_helpers)
            stubs["sglang.srt.utils"].kill_process_tree = process_helpers.kill_process_tree
        exec(compile(source, str(path), "exec"), endpoint.__dict__)
        stubs["sglang.benchmark"].endpoint = endpoint
        yield endpoint


def run_tests(repo, revision):
    for endpoint in load_endpoint(repo, revision):
        path = repo / "test" / "registered" / "unit" / "bench" / "test_endpoint.py"
        spec = importlib.util.spec_from_file_location("test_endpoint", path)
        tests = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tests)
        suite = unittest.defaultTestLoader.loadTestsFromModule(tests)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if result.wasSuccessful() else 1


class OwnedProcess:
    def __init__(self):
        self.process = None

    def start(self):
        self.process = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    @property
    def pid(self):
        return self.process.pid if self.process else None

    @property
    def exitcode(self):
        return self.process.poll() if self.process else None

    def is_alive(self):
        return self.process is not None and self.process.poll() is None

    def cleanup(self):
        if self.process:
            if self.process.poll() is None:
                terminate_owned_tree(self.process.pid)
            self.process.wait(timeout=5)


def experiment(repo, output):
    rows = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            threading.Event().wait(0.6)
            try:
                self.send_response(503)
                self.end_headers()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        # Initialize requests' lazy imports before scoped sys.modules isolation.
        requests.get(f"http://127.0.0.1:{server.server_port}/v1/models", timeout=2)
        for repeat in range(5):
            for label, revision in (("baseline", BASELINE), ("patched", None)):
                for endpoint in load_endpoint(repo, revision):
                    for scenario in ("interrupted_probe", "slow_readiness"):
                        process = OwnedProcess()
                        first = [True]
                        real_probe = endpoint.server_is_up

                        def probe(url, timeout=600):
                            if first[0]:
                                first[0] = False
                                return False
                            if scenario == "interrupted_probe":
                                raise KeyboardInterrupt("experiment cancellation")
                            return real_probe(url, timeout=timeout)

                        original_sleep = time.sleep
                        error = None
                        started = time.monotonic()
                        try:
                            with (
                                patch.object(endpoint, "DEFAULT_TIMEOUT", 0.2),
                                patch.object(endpoint, "resolve_base_url", return_value=f"http://127.0.0.1:{server.server_port}"),
                                patch.object(endpoint.multiprocessing, "get_context") as context,
                                patch.object(endpoint, "server_is_up", side_effect=probe),
                                patch.object(endpoint.time, "sleep", side_effect=lambda seconds: original_sleep(min(seconds, 0.01))),
                            ):
                                context.return_value.Process.return_value = process
                                endpoint.launch_or_reuse_server(None, ServerArgs())
                        except (KeyboardInterrupt, TimeoutError) as exc:
                            error = type(exc).__name__
                        finally:
                            elapsed = time.monotonic() - started
                            orphan = process.is_alive()
                            process.cleanup()
                        rows.append(dict(
                            repeat=repeat, revision=label, scenario=scenario,
                            elapsed_seconds=elapsed, child_alive_at_return=orphan,
                            exception=error, pid=process.pid,
                        ))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    summary = []
    for scenario in ("interrupted_probe", "slow_readiness"):
        for revision in ("baseline", "patched"):
            group = [r for r in rows if r["scenario"] == scenario and r["revision"] == revision]
            summary.append(dict(
                scenario=scenario, revision=revision, runs=len(group),
                median_seconds=statistics.median(r["elapsed_seconds"] for r in group),
                surviving_children=sum(r["child_alive_at_return"] for r in group),
            ))
    result = dict(
        baseline=BASELINE,
        python=sys.version, platform=sys.platform,
        limitations=[
            "CPU lifecycle experiment, not model inference or GPU throughput.",
            "Runtime imports stubbed; actual endpoint source, requests HTTP and owned child processes.",
            (
                "Windows uses a psutil process-kill adapter; upstream Linux process helper not exercised."
                if sys.platform == "win32"
                else "Linux endpoint cleanup uses the checkout's actual kill_process_tree helper."
            ),
            "Timeout scaled to 0.2s; slow HTTP response 0.6s; retry sleep capped at 0.01s in both arms.",
            "Each surviving baseline child is cleaned up by the harness immediately after measurement.",
        ],
        summary=summary, rows=rows,
    )
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--experiment", type=Path)
    args = parser.parse_args()
    if args.experiment:
        experiment(args.repo, args.experiment)
    else:
        raise SystemExit(run_tests(args.repo, BASELINE if args.baseline else None))
