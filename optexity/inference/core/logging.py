import asyncio
import base64
import io
import json
import logging
import shutil
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin

import aiofiles
import httpx

from optexity.schema.automation import ActionNode, PrivateNode
from optexity.schema.memory import Memory
from optexity.schema.task import Task
from optexity.schema.token_usage import TokenUsage
from optexity.utils.proxy_config import PROXY_ASSIGNMENT
from optexity.utils.settings import settings
from optexity.utils.utils import save_screenshot

logger = logging.getLogger(__name__)

# Loggers whose records belong in the per-task optexity.log the dashboard shows.
# optexity_private is a separate top-level package, so a handler on "optexity"
# alone never sees portal logs.
_TASK_LOG_LOGGER_NAMES = ("optexity", "optexity_private")

UPLOAD_TIMEOUT = httpx.Timeout(
    connect=settings.UPLOAD_CONNECT_TIMEOUT_SECONDS,
    write=settings.UPLOAD_WRITE_TIMEOUT_SECONDS,
    read=settings.UPLOAD_READ_TIMEOUT_SECONDS,
    pool=settings.UPLOAD_POOL_TIMEOUT_SECONDS,
)


def attach_task_log_file(task: Task) -> logging.Handler:
    """Append this task's ``logs/optexity.log``, including portal loggers.

    ``run_automation`` writes that file for browser tasks. Marketplace
    functions run in this process and never enter ``run_automation``, so
    without this their ``ctx.log`` / ``logger`` lines stay on stdout and the
    task-logs page stays empty.
    """
    task.log_file_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(str(task.log_file_path))
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s.%(funcName)s: %(message)s"
        )
    )
    # Root stays at WARNING. Raise the portal logger here as well as in
    # package init so info/debug records exist for this handler to write.
    logging.getLogger("optexity_private").setLevel(logging.DEBUG)
    for name in _TASK_LOG_LOGGER_NAMES:
        logging.getLogger(name).addHandler(file_handler)
    return file_handler


def detach_task_log_file(file_handler: logging.Handler) -> None:
    """Flush and unhook a handler from :func:`attach_task_log_file`.

    Close before the trajectory tar is built so the uploaded file includes
    the last lines, and so the next task on this process does not keep writing
    into a finished task's log.
    """
    file_handler.flush()
    file_handler.close()
    for name in _TASK_LOG_LOGGER_NAMES:
        logging.getLogger(name).removeHandler(file_handler)


def create_tar_in_memory(
    directory: Path | str, name: str, exclude_dirs: list[str] | None = None
) -> io.BytesIO:
    if isinstance(directory, str):
        directory = Path(directory)

    exclude_prefixes = tuple(f"{name}/{d}" for d in exclude_dirs or [])

    def tar_filter(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
        if tarinfo.name in exclude_prefixes or tarinfo.name.startswith(
            tuple(f"{prefix}/" for prefix in exclude_prefixes)
        ):
            return None
        return tarinfo

    tar_bytes = io.BytesIO()
    with tarfile.open(fileobj=tar_bytes, mode="w:gz") as tar:
        tar.add(directory, arcname=name, filter=tar_filter if exclude_dirs else None)
    tar_bytes.seek(0)  # rewind to start
    return tar_bytes


def _rewind_upload(payload) -> None:
    """Put a file-like upload back at the start so a retry sends the full body.

    httpx reads a ``BytesIO`` while sending. A connection reset after that
    leaves the buffer at the end, and the next attempt would upload nothing.
    """
    if isinstance(payload, tuple) and len(payload) >= 2:
        inner = payload[1]
        if isinstance(inner, tuple):
            _rewind_upload(inner)
            return
        fileobj = inner
    else:
        fileobj = payload
    if hasattr(fileobj, "seek"):
        fileobj.seek(0)


def _rewind_request_body(kwargs: dict) -> None:
    content = kwargs.get("content")
    if hasattr(content, "seek"):
        content.seek(0)
    files = kwargs.get("files")
    if isinstance(files, dict):
        payloads = files.values()
    elif isinstance(files, (list, tuple)):
        payloads = files
    else:
        return
    for payload in payloads:
        _rewind_upload(payload)


async def _post_server(
    label: str,
    url: str,
    *,
    headers: dict[str, str],
    timeout: httpx.Timeout | float = 30.0,
    **kwargs,
) -> httpx.Response:
    """POST to the bridge, retrying connection errors and 5xx for
    ``SERVER_CALLBACK_RETRY_SECONDS``.

    A refused connection fails immediately, so the waits between attempts are
    what cover the few seconds the bridge is down. 4xx is raised at once.
    """
    deadline = time.monotonic() + settings.SERVER_CALLBACK_RETRY_SECONDS
    delay = 1.0
    attempt = 0
    while True:
        attempt += 1
        _rewind_request_body(kwargs)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(url, headers=headers, **kwargs)
            if response.status_code < 500:
                response.raise_for_status()
                return response
            last_error: Exception = httpx.HTTPStatusError(
                f"HTTP {response.status_code}",
                request=response.request,
                response=response,
            )
        except httpx.HTTPStatusError:
            raise
        except httpx.TransportError as exc:
            last_error = exc

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise last_error
        sleep_for = min(delay, remaining)
        logger.warning(
            "%s attempt %d failed (%s); retrying in %.0fs",
            label,
            attempt,
            last_error,
            sleep_for,
        )
        await asyncio.sleep(sleep_for)
        delay = min(delay * 2, 8.0)


async def start_task_in_server(task: Task):
    try:
        task.started_at = datetime.now(timezone.utc)
        task.status = "running"

        url = urljoin(settings.SERVER_URL, settings.START_TASK_ENDPOINT)
        headers = {"x-api-key": task.api_key}
        body = {
            "task_id": task.task_id,
            "started_at": task.started_at.isoformat(),
        }
        if task.allocated_at:
            body["allocated_at"] = task.allocated_at.isoformat()
        response = await _post_server(
            f"start_task {task.task_id}",
            url,
            headers=headers,
            json=body,
        )
        return response.json()
    except httpx.HTTPStatusError as e:
        raise ValueError(
            f"Failed to start task in server: {e.response.status_code} - {e.response.text}"
        )
    except Exception as e:
        raise ValueError(f"Failed to start task in server: {e}")


async def complete_task_in_server(
    task: Task,
    token_usage: TokenUsage | None,
    child_process_id: int,
    unique_child_arn: str | None = None,
) -> dict | None:
    """Report the task's terminal status. Retries 5xx / transport failures
    for ``SERVER_CALLBACK_RETRY_SECONDS``.

    This callback is the only thing that writes the task's terminal row, so
    dropping it on a transient server error leaves the task stuck in "running".
    """
    task.completed_at = datetime.now(timezone.utc)

    url = urljoin(settings.SERVER_URL, settings.COMPLETE_TASK_ENDPOINT)
    headers = {"x-api-key": task.api_key}
    body = {
        "task_id": task.task_id,
        "child_process_id": child_process_id,
        "unique_child_arn": unique_child_arn,
        "completed_at": task.completed_at.isoformat(),
        "status": task.status,
        "error": task.error,
        "retry_count": task.retry_count + 1,
    }
    assignment = PROXY_ASSIGNMENT.get()
    if assignment is not None and assignment.used:
        body["proxy_used"] = True
    if token_usage:
        body["token_usage"] = token_usage.model_dump()

    try:
        response = await _post_server(
            f"complete_task {task.task_id}",
            url,
            headers=headers,
            json=body,
        )
        return response.json()
    except httpx.HTTPStatusError as e:
        logger.error(
            f"Failed to complete task in server: {e.response.status_code} - {e.response.text}"
        )
        return None
    except Exception as e:
        logger.error(f"Failed to complete task in server: {e}")
        return None


async def save_output_data_in_server(task: Task, memory: Memory):
    try:
        if len(memory.variables.output_data) == 0 and memory.final_screenshot is None:
            return

        url = urljoin(settings.SERVER_URL, settings.SAVE_OUTPUT_DATA_ENDPOINT)
        headers = {"x-api-key": task.api_key}

        output_data = [
            output_data.model_dump(exclude_none=True, exclude={"screenshot"})
            for output_data in memory.variables.output_data
        ]
        output_data = [data for data in output_data if data and len(data.keys()) > 0]
        body = {
            "task_id": task.task_id,
            "output_data": output_data,
            "final_screenshot": memory.final_screenshot,
            "unique_child_arn": memory.unique_child_arn,
            "system_info": [
                system_info.model_dump(mode="json")
                for system_info in memory.system_info_tracking
            ],
        }

        for_loop_status = []
        for loop_status in memory.variables.for_loop_status:
            loop_status = [item.model_dump(exclude_none=True) for item in loop_status]
            for_loop_status.append(loop_status)

        if len(for_loop_status) > 0:
            body["for_loop_status"] = for_loop_status

        response = await _post_server(
            f"save_output_data {task.task_id}",
            url,
            headers=headers,
            json=body,
        )
        return response.json()
    except httpx.HTTPStatusError as e:
        logger.error(
            f"Failed to save output data in server: {e.response.status_code} - {e.response.text}"
        )
    except Exception as e:
        logger.error(f"Failed to save output data in server: {e}")


async def save_downloads_in_server(task: Task, memory: Memory):
    from optexity.inference.core.script_context import sanitize_download_filename

    upload_start = None
    try:
        headers = {"x-api-key": task.api_key}

        downloads = [
            download
            for download in task.downloads_directory.iterdir()
            if download.is_file()
        ]
        logger.info(
            f"[save_downloads_in_server] task={task.task_id} "
            f"found {len(downloads)} download file(s): "
            f"{[(d.name, d.stat().st_size) for d in downloads]}"
        )
        # Downloads stay on disk until their own PUT: a doc-heavy task can pull
        # tens of files, and holding them all in memory at once is what OOM-kills
        # a lite worker. Screenshots are already decoded in memory.
        files: list[tuple[str, Path | bytes]] = [
            (sanitize_download_filename(d.name), d) for d in downloads
        ]

        for data in memory.variables.output_data:
            if data.screenshot:
                files.append(
                    (data.screenshot.filename, base64.b64decode(data.screenshot.base64))
                )

        if memory.final_screenshot:
            files.append(
                ("final_screenshot.png", base64.b64decode(memory.final_screenshot))
            )

        if len(files) == 0:
            return

        request_urls_url = urljoin(
            settings.SERVER_URL, settings.REQUEST_DOWNLOAD_UPLOAD_URLS_ENDPOINT
        )
        response = await _post_server(
            f"request_download_upload_urls {task.task_id}",
            request_urls_url,
            headers=headers,
            json={
                "task_id": task.task_id,
                "filenames": [filename for filename, _ in files],
            },
        )
        uploads_by_filename = {
            upload["filename"]: upload for upload in response.json()["uploads"]
        }

        upload_start = time.monotonic()
        logger.info(
            f"[save_downloads_in_server] task={task.task_id} "
            f"starting direct-to-S3 upload of {len(files)} file(s): "
            f"{[(f, uploads_by_filename[f]['content_type']) for f, _ in files if f in uploads_by_filename]}"
        )
        uploaded_filenames = []
        async with httpx.AsyncClient(timeout=UPLOAD_TIMEOUT) as client:
            for filename, source in files:
                upload = uploads_by_filename.get(filename)
                if upload is None:
                    logger.warning(
                        f"[save_downloads_in_server] task={task.task_id} "
                        f"no presigned upload_url returned for {filename!r}, skipping"
                    )
                    continue
                put_start = time.monotonic()
                try:
                    # Read inside the loop so only one file is resident at a
                    # time; the previous one is released on reassignment.
                    content = (
                        source
                        if isinstance(source, bytes)
                        else await asyncio.to_thread(source.read_bytes)
                    )
                except OSError as e:
                    logger.error(
                        f"[save_downloads_in_server] task={task.task_id} "
                        f"could not read {filename!r}, skipping: {type(e).__name__}: {e}"
                    )
                    continue
                try:
                    put_response = await client.put(
                        upload["upload_url"],
                        content=content,
                        headers={"Content-Type": upload["content_type"]},
                    )
                    put_response.raise_for_status()
                    uploaded_filenames.append(filename)
                    logger.info(
                        f"[save_downloads_in_server] task={task.task_id} "
                        f"uploaded {filename!r} ({len(content)} bytes) in "
                        f"{time.monotonic() - put_start:.2f}s"
                    )
                except httpx.HTTPStatusError as e:
                    logger.error(
                        f"[save_downloads_in_server] task={task.task_id} "
                        f"S3 PUT for {filename!r} ({len(content)} bytes) rejected after "
                        f"{time.monotonic() - put_start:.2f}s: "
                        f"{e.response.status_code} - {e.response.text}"
                    )
                except httpx.HTTPError as e:
                    request_url = e.request.url if e.request is not None else None
                    logger.error(
                        f"[save_downloads_in_server] task={task.task_id} "
                        f"S3 PUT for {filename!r} ({len(content)} bytes) failed after "
                        f"{time.monotonic() - put_start:.2f}s: "
                        f"{type(e).__name__}: {e!r} (url={request_url})"
                    )

        logger.info(
            f"[save_downloads_in_server] task={task.task_id} "
            f"uploaded {len(uploaded_filenames)}/{len(files)} file(s) to S3 in "
            f"{time.monotonic() - upload_start:.2f}s"
        )

        if len(uploaded_filenames) == 0:
            return

        confirm_payload: dict = {
            "task_id": task.task_id,
            "filenames": uploaded_filenames,
        }
        downloads_metadata = {
            name: memory.download_metadata[name]
            for name in uploaded_filenames
            if name in memory.download_metadata
        }
        if downloads_metadata:
            confirm_payload["downloads_metadata"] = downloads_metadata

        confirm_url = urljoin(settings.SERVER_URL, settings.CONFIRM_DOWNLOADS_ENDPOINT)
        response = await _post_server(
            f"confirm_downloads {task.task_id}",
            confirm_url,
            headers=headers,
            json=confirm_payload,
        )
        response_json = response.json()
        logger.info(
            f"[save_downloads_in_server] task={task.task_id} "
            f"upload succeeded in {time.monotonic() - upload_start:.2f}s, "
            f"status={response.status_code}, response={response_json}"
        )
        return response_json
    except httpx.HTTPStatusError as e:
        elapsed = time.monotonic() - upload_start if upload_start is not None else None
        logger.error(
            f"[save_downloads_in_server] task={task.task_id} "
            f"failed after {elapsed}s: "
            f"{e.response.status_code} - {e.response.text}"
        )
    except Exception as e:
        elapsed = time.monotonic() - upload_start if upload_start is not None else None
        logger.error(
            f"[save_downloads_in_server] task={task.task_id} "
            f"failed after {elapsed}s: {type(e).__name__}: {e}"
        )


async def save_trajectory_in_server(task: Task):
    upload_start = None
    try:
        url = urljoin(settings.SERVER_URL, settings.SAVE_TRAJECTORY_ENDPOINT)
        headers = {"x-api-key": task.api_key}

        data = {
            "task_id": task.task_id,  # form field
        }

        tar_start = time.monotonic()
        tar_bytes = await asyncio.to_thread(
            create_tar_in_memory, task.task_directory, task.task_id, ["downloads"]
        )
        tar_size = tar_bytes.getbuffer().nbytes
        logger.info(
            f"[save_trajectory_in_server] task={task.task_id} "
            f"tar built in {time.monotonic() - tar_start:.2f}s, size={tar_size} bytes"
        )
        files = {
            "compressed_trajectory": (
                f"{task.task_id}.tar.gz",
                tar_bytes,
                "application/gzip",
            )
        }
        upload_start = time.monotonic()
        response = await _post_server(
            f"save_trajectory {task.task_id}",
            url,
            headers=headers,
            timeout=UPLOAD_TIMEOUT,
            data=data,
            files=files,
        )
        response_json = response.json()
        logger.info(
            f"[save_trajectory_in_server] task={task.task_id} "
            f"upload succeeded in {time.monotonic() - upload_start:.2f}s, "
            f"status={response.status_code}"
        )
        return response_json
    except httpx.HTTPStatusError as e:
        elapsed = time.monotonic() - upload_start if upload_start is not None else None
        logger.error(
            f"[save_trajectory_in_server] task={task.task_id} "
            f"failed after {elapsed}s: {e.response.status_code} - {e.response.text}"
        )
    except Exception as e:
        elapsed = time.monotonic() - upload_start if upload_start is not None else None
        logger.error(
            f"[save_trajectory_in_server] task={task.task_id} "
            f"failed after {elapsed}s: {type(e).__name__}: {e}"
        )


def _redact_callback_data(data: dict) -> dict:
    """Return a copy of the callback payload with secrets masked, safe to log."""
    redacted = dict(data)
    if redacted.get("task_callback_api_key"):
        redacted["task_callback_api_key"] = "***"
    callback_url = redacted.get("callback_url")
    if isinstance(callback_url, dict):
        callback_url = dict(callback_url)
        for secret_key in ("api_key", "password"):
            if callback_url.get(secret_key):
                callback_url[secret_key] = "***"
        redacted["callback_url"] = callback_url
    return redacted


async def initiate_callback(task: Task):

    if settings.DEPLOYMENT == "dev" and settings.LOCAL_CALLBACK_URL is not None:
        logger.info("initiating local callback")
        callback_data = None
        try:
            url = urljoin(settings.SERVER_URL, settings.GET_CALLBACK_DATA_ENDPOINT)
            headers = {"x-api-key": task.api_key}
            data = {
                "task_id": task.task_id,
                "endpoint_name": task.endpoint_name,
            }
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(url, headers=headers, json=data)
                response.raise_for_status()
                callback_data = response.json()["data"]
        except Exception as e:
            logger.error(f"Failed to get callback data: {e}")
            return

        if callback_data is None:
            return

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    settings.LOCAL_CALLBACK_URL, json=callback_data
                )
                response.raise_for_status()
        except Exception as e:
            logger.error(f"Failed to initiate local callback: {e}")
            return

        return

    try:
        logger.info("initiating callback")
        if task.callback_url is None and task.task_callback_url is None:
            return

        url = urljoin(settings.SERVER_URL, settings.INITIATE_CALLBACK_ENDPOINT)
        headers = {"x-api-key": task.api_key}

        data: dict = {
            "task_id": task.task_id,
            "endpoint_name": task.endpoint_name,
            "task_callback_url": task.task_callback_url,
            "task_callback_api_key": task.task_callback_api_key,
        }
        if task.callback_url is not None:
            data["callback_url"] = task.callback_url.model_dump()

        logger.info(
            "Sending callback for task %s to %s with data: %s",
            task.task_id,
            url,
            _redact_callback_data(data),
        )

        async with httpx.AsyncClient(timeout=30.0) as client:

            response = await client.post(url, headers=headers, json=data)

            response.raise_for_status()
            result = response.json()
            logger.info(
                "Callback for task %s succeeded (status=%s): %s",
                task.task_id,
                response.status_code,
                result,
            )
            return result
    except httpx.HTTPStatusError as e:
        logger.error(
            "Callback for task %s failed with HTTP %s: %s",
            task.task_id,
            e.response.status_code,
            e.response.text,
        )
    except Exception as e:
        logger.error("Callback for task %s failed: %s", task.task_id, e)


async def save_private_node_state_locally(
    task: Task, memory: Memory, private_node: PrivateNode
):
    """Write a lightweight step folder for a private node.

    No screenshot, AX tree, or browser state — private handlers run too often
    for that, and capturing would leak the previous public step's artifacts.
    """
    try:
        completed_at = datetime.now(timezone.utc).isoformat()
        automation_state = memory.automation_state
        step_directory = (
            task.logs_directory / f"step_{str(automation_state.step_index)}"
        )
        step_directory.mkdir(parents=True, exist_ok=True)

        state_dict = {
            "step_index": automation_state.step_index,
            "try_index": automation_state.try_index,
            "completed_at": completed_at,
            "started_at": (task.started_at.isoformat() if task.started_at else None),
        }

        async with aiofiles.open(step_directory / "state.json", "w") as f:
            await f.write(json.dumps(state_dict, indent=4))

        async with aiofiles.open(step_directory / "private_node.json", "w") as f:
            await f.write(
                json.dumps(
                    {"type": "private_node", "handler": private_node.handler},
                    indent=4,
                )
            )
    except Exception as e:
        logger.error(f"Failed to save private node state locally: {e}")


async def save_latest_memory_state_locally(
    task: Task, memory: Memory, node: ActionNode | None
):

    try:
        # Captured here because this runs in run_node's `finally`, i.e. right after the
        # step's action has completed (or failed) — so it is the action-completion time.
        completed_at = datetime.now(timezone.utc).isoformat()
        browser_state = memory.browser_states[-1]
        automation_state = memory.automation_state
        step_directory = (
            task.logs_directory / f"step_{str(automation_state.step_index)}"
        )
        step_directory.mkdir(parents=True, exist_ok=True)

        if browser_state.screenshot:
            await save_screenshot(
                browser_state.screenshot, step_directory / "screenshot.png"
            )
        else:
            logger.warning(
                "No screenshot found for step %s", automation_state.step_index
            )

        state_dict = {
            "title": browser_state.title,
            "url": browser_state.url,
            "step_index": automation_state.step_index,
            "try_index": automation_state.try_index,
            "completed_at": completed_at,
            "started_at": (task.started_at.isoformat() if task.started_at else None),
            "downloaded_files": [
                downloaded_file.name for downloaded_file in memory.downloads
            ],
            "token_usage": memory.token_usage.model_dump(),
            "unique_child_arn": memory.unique_child_arn,
            "system_info": browser_state.system_info.model_dump(mode="json"),
        }

        async with aiofiles.open(step_directory / "state.json", "w") as f:
            await f.write(json.dumps(state_dict, indent=4))

        if browser_state.axtree:
            async with aiofiles.open(step_directory / "axtree.txt", "w") as f:
                await f.write(browser_state.axtree)

        if browser_state.final_prompt:
            async with aiofiles.open(step_directory / "final_prompt.txt", "w") as f:
                await f.write(browser_state.final_prompt)

        if browser_state.llm_response:
            async with aiofiles.open(step_directory / "llm_response.json", "w") as f:
                await f.write(json.dumps(browser_state.llm_response, indent=4))

        if browser_state.locator_candidates:
            async with aiofiles.open(
                step_directory / "locator_candidates.json", "w"
            ) as f:
                await f.write(json.dumps(browser_state.locator_candidates, indent=4))

        if node:
            async with aiofiles.open(step_directory / "action_node.json", "w") as f:
                await f.write(
                    json.dumps(
                        node.model_dump(exclude_none=True, exclude_defaults=True),
                        indent=4,
                    )
                )

        async with aiofiles.open(step_directory / "input_parameters.json", "w") as f:
            await f.write(json.dumps(task.input_parameters, indent=4))

        async with aiofiles.open(step_directory / "secure_parameters.json", "w") as f:
            secure_parameters = {
                key: [
                    a.model_dump(exclude_none=True, exclude_defaults=True)
                    for a in value
                ]
                for key, value in task.secure_parameters.items()
            }
            await f.write(json.dumps(secure_parameters, indent=4))

        async with aiofiles.open(step_directory / "generated_variables.json", "w") as f:
            await f.write(json.dumps(memory.variables.generated_variables, indent=4))

        async with aiofiles.open(step_directory / "output_data.json", "w") as f:
            await f.write(
                json.dumps(
                    [
                        output_data.model_dump(
                            exclude_none=True,
                            exclude={"screenshot"},
                            exclude_defaults=True,
                        )
                        for output_data in memory.variables.output_data
                    ],
                    indent=4,
                )
            )

        for output_data in memory.variables.output_data:
            if output_data.screenshot:
                async with aiofiles.open(
                    step_directory
                    / f"screenshot_{output_data.screenshot.filename}.png",
                    "wb",
                ) as f:
                    await f.write(base64.b64decode(output_data.screenshot.base64))
    except Exception as e:
        logger.error(f"Failed to save latest memory state locally: {e}")


async def delete_local_data(task: Task):
    try:
        if settings.DEPLOYMENT == "dev" or task.task_directory is None:
            return

        shutil.rmtree(task.task_directory, ignore_errors=True)
    except Exception as e:
        logger.error(f"Failed to delete local data: {e}")
