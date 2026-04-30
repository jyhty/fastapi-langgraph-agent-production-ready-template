"""Code execution tool for LangGraph — safely runs student code and returns output.

Supports Python (direct execution) and C/C++ (compile then run).
Uses subprocess with resource limits for safety: timeout, memory cap, file size cap.
"""

import os
import resource
import subprocess
import tempfile
import uuid

from langchain_core.tools import tool

from app.core.logging import logger

TIMEOUT_SECONDS = 10
MAX_MEMORY_MB = 512
MAX_OUTPUT_BYTES = 100 * 1024


def _limit_resources():
    """Apply resource limits to current process (called before exec)."""
    try:
        resource.setrlimit(resource.RLIMIT_AS, (MAX_MEMORY_MB * 1024 * 1024, MAX_MEMORY_MB * 1024 * 1024))
    except Exception:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_OUTPUT_BYTES, MAX_OUTPUT_BYTES))
    except Exception:
        pass


@tool
def execute_code(code: str, language: str = "python") -> str:
    """Execute student code and return the output including any error messages.

    Use this tool whenever a student asks you to run their code, test a code snippet,
    or verify whether their program works correctly. The tool captures stdout, stderr,
    exit code, and timeout information — use this output to provide accurate feedback
    to the student.

    IMPORTANT: Only call this tool with complete, runnable code. If the student's code
    is incomplete or clearly has syntax errors, explain the issue first before running.

    Args:
        code: Complete source code to execute.
        language: Programming language. Supported values: "python", "c", "cpp".
            Default is "python".

    Returns:
        str: Formatted execution result including stdout, stderr, exit code,
            and timeout status.
    """
    language = language.strip().lower()

    if language == "python":
        return _execute_python(code)

    if language in ("c", "cpp"):
        return _execute_compiled(code, language)

    return f"❌ Unsupported language: {language}. Supported: python, c, cpp"


def _execute_python(code: str) -> str:
    """Execute Python code via subprocess with resource limits."""
    tmp_path = os.path.join(tempfile.gettempdir(), f"edu_code_{uuid.uuid4().hex[:8]}.py")
    try:
        with open(tmp_path, "w") as f:
            f.write(code)

        result = subprocess.run(
            ["python3", tmp_path],
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
            preexec_fn=_limit_resources,
        )

        return _format_result(result)
    except subprocess.TimeoutExpired:
        return "⏱️ 运行超时（超过 {} 秒），可能存在死循环或无限递归。请检查循环终止条件。".format(TIMEOUT_SECONDS)
    except Exception as e:
        logger.error("code_execution_error", error=str(e), language="python")
        return "❌ 执行失败: {}".format(str(e))
    finally:
        _cleanup(tmp_path)


def _execute_compiled(code: str, language: str) -> str:
    """Compile and execute C/C++ code."""
    suffix = ".c" if language == "c" else ".cpp"
    compiler = "gcc" if language == "c" else "g++"
    tmp_id = uuid.uuid4().hex[:8]
    src_path = os.path.join(tempfile.gettempdir(), f"edu_code_{tmp_id}{suffix}")
    bin_path = os.path.join(tempfile.gettempdir(), f"edu_code_{tmp_id}")

    try:
        with open(src_path, "w") as f:
            f.write(code)

        compile_result = subprocess.run(
            [compiler, src_path, "-o", bin_path, "-Wall"],
            capture_output=True,
            text=True,
            timeout=15,
        )

        if compile_result.returncode != 0:
            return _format_compile_error(compile_result.stderr, language)

        run_result = subprocess.run(
            [bin_path],
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
            preexec_fn=_limit_resources,
        )

        return _format_result(run_result)
    except subprocess.TimeoutExpired:
        return "⏱️ 运行超时（超过 {} 秒），可能存在死循环或无限递归。".format(TIMEOUT_SECONDS)
    except Exception as e:
        logger.error("code_execution_error", error=str(e), language=language)
        return "❌ 执行失败: {}".format(str(e))
    finally:
        _cleanup(src_path)
        _cleanup(bin_path)


def _format_result(result: subprocess.CompletedProcess) -> str:
    """Format a completed subprocess result into a human-readable string."""
    parts = []

    if result.returncode == 0:
        parts.append("✅ 运行成功 (exit code: 0)")
    else:
        parts.append("❌ 运行失败 (exit code: {})".format(result.returncode))

    if result.stdout:
        parts.append("\n--- stdout ---")
        parts.append(result.stdout.rstrip())

    if result.stderr:
        parts.append("\n--- stderr ---")
        parts.append(result.stderr.rstrip())

    return "\n".join(parts)


def _format_compile_error(stderr: str, language: str) -> str:
    """Format a compilation error for C/C++."""
    lang_label = "C" if language == "c" else "C++"
    return "❌ {} 编译失败:\n{}".format(lang_label, stderr.rstrip())


def _cleanup(path: str) -> None:
    """Remove a temporary file if it exists."""
    try:
        if os.path.exists(path):
            os.remove(path)
    except Exception:
        pass
