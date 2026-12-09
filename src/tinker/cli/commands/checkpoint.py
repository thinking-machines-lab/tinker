"""Commands for managing checkpoints.

This module implements the 'tinker checkpoint' commands, including:
- list: List all checkpoints or checkpoints for a specific run
- info: Show details of a specific checkpoint
- download: Download training, sampler and external weights checkpoints
"""

from typing import TYPE_CHECKING, Any, Dict, List, Literal

import click

if TYPE_CHECKING:
    from datetime import datetime

    from tinker import ParsedCheckpointTinkerPath
    from tinker.lib.public_interfaces.rest_client import RestClient
    from tinker.types import Checkpoint, TrainingRun

from ..client import create_rest_client, create_service_client, handle_api_errors
from ..context import CLIContext
from ..exceptions import TinkerCliError
from ..output import OutputBase, format_bool, format_size, format_timestamp

_DOWNLOADABLE_PATH_HINT = (
    "Training (tinker://run-id/weights/name), sampler (tinker://run-id/sampler_weights/name) "
    "and external weights (tinker://run-id/external_weights/name) checkpoints can be downloaded."
)

# Lifetime of the temporary external weights export a training or sampler checkpoint is
# downloaded through; renewed whenever download URLs are re-signed.
_TEMPORARY_EXPORT_TTL_SECONDS = 3600


class CheckpointListOutput(OutputBase):
    """Output for 'tinker checkpoint list' command."""

    def __init__(
        self,
        checkpoints: List["Checkpoint"],
        run_id: str | None = None,
        total_count: int | None = None,
        shown_count: int | None = None,
    ):
        """Initialize with list of checkpoints.

        Args:
            checkpoints: List of Checkpoint objects
            run_id: Optional training run ID if filtering by run
            total_count: Total number of checkpoints available
            shown_count: Number of checkpoints shown in this response
        """
        self.checkpoints = checkpoints
        self.run_id = run_id
        self.total_count = total_count
        self.shown_count = shown_count if shown_count is not None else len(checkpoints)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON output."""
        result = {}
        if self.run_id:
            result["run_id"] = self.run_id

        # Check if these are Pydantic models
        if self.checkpoints and hasattr(self.checkpoints[0], "model_dump"):
            result["checkpoints"] = [c.model_dump() for c in self.checkpoints]
        else:
            result["checkpoints"] = [dict(c) for c in self.checkpoints]

        return result

    def get_title(self) -> str | None:
        """Return title for table output."""
        count = len(self.checkpoints)

        if self.run_id:
            if count == 0:
                return f"No checkpoints found for run {self.run_id}"
            elif count == 1:
                title = f"1 checkpoint for run {self.run_id}"
            else:
                title = f"{count} checkpoints for run {self.run_id}"
        else:
            if count == 0:
                return "No checkpoints found"
            elif count == 1:
                title = "1 checkpoint"
            else:
                title = f"{count} checkpoints"

        # Add information about remaining checkpoints if available
        if self.total_count is not None and self.total_count > self.shown_count:
            remaining = self.total_count - self.shown_count
            if remaining == 1:
                title += " (1 more not shown, use --limit to see more)"
            else:
                title += f" ({remaining} more not shown, use --limit to see more)"

        return title

    def get_table_columns(self) -> List[str]:
        """Return column headers for table output."""
        return ["Checkpoint ID", "Type", "Size", "Public", "Created", "Expires", "Path"]

    def get_table_rows(self) -> List[List[str]]:
        """Return rows for table output."""
        rows = []
        for ckpt in self.checkpoints:
            rows.append(
                [
                    ckpt.checkpoint_id,
                    ckpt.checkpoint_type,
                    format_size(ckpt.size_bytes)
                    if hasattr(ckpt, "size_bytes") and ckpt.size_bytes is not None
                    else "N/A",
                    format_bool(ckpt.public),
                    format_timestamp(ckpt.time),
                    format_timestamp(ckpt.expires_at) if ckpt.expires_at else "Never",
                    ckpt.tinker_path,
                ]
            )
        return rows


class CheckpointInfoOutput(OutputBase):
    """Output for 'tinker checkpoint info' command."""

    def __init__(self, checkpoint: "Checkpoint", training_run: "TrainingRun"):
        """Initialize with a single checkpoint.

        Args:
            checkpoint: Checkpoint object
            training_run: TrainingRun object for additional info like LoRA rank
        """
        self.checkpoint = checkpoint
        self.training_run = training_run

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON output."""
        if hasattr(self.checkpoint, "model_dump"):
            result = self.checkpoint.model_dump()
        else:
            result = dict(self.checkpoint)

        # Add training run info
        result["is_lora"] = self.training_run.is_lora
        result["lora_rank"] = self.training_run.lora_rank

        return result

    def get_title(self) -> str | None:
        """Return title for table output."""
        return f"Checkpoint: {self.checkpoint.checkpoint_id}"

    def get_table_columns(self) -> List[str]:
        """Return column headers for table output."""
        return ["Property", "Value"]

    def get_table_rows(self) -> List[List[str]]:
        """Return rows for table output."""
        rows = [
            ["Checkpoint ID", self.checkpoint.checkpoint_id],
            ["Type", self.checkpoint.checkpoint_type],
            ["Tinker Path", self.checkpoint.tinker_path],
        ]

        # Size if available
        if hasattr(self.checkpoint, "size_bytes") and self.checkpoint.size_bytes is not None:
            rows.append(["Size", format_size(self.checkpoint.size_bytes)])

        # Public status
        rows.append(["Public", format_bool(self.checkpoint.public)])

        # Creation time
        rows.append(["Created", format_timestamp(self.checkpoint.time)])

        # Expiration time
        if self.checkpoint.expires_at:
            rows.append(["Expires", format_timestamp(self.checkpoint.expires_at)])
        else:
            rows.append(["Expires", "Never"])

        # Parse training run ID from path
        if self.checkpoint.tinker_path.startswith("tinker://"):
            parts = self.checkpoint.tinker_path.replace("tinker://", "").split("/")
            if parts:
                rows.append(["Training Run ID", parts[0]])

        # LoRA information from training run
        if self.training_run.is_lora:
            if self.training_run.lora_rank:
                rows.append(["LoRA", f"Yes (Rank {self.training_run.lora_rank})"])
            else:
                rows.append(["LoRA", "Yes"])
        else:
            rows.append(["LoRA", "No"])

        return rows


class CheckpointDownloadOutput(OutputBase):
    """Output for 'tinker checkpoint download' command."""

    def __init__(
        self,
        checkpoint_path: str,
        file_size_bytes: int | None = None,
        destination: str | None = None,
    ):
        """Initialize with download information.

        Args:
            checkpoint_path: The tinker path to the checkpoint
            file_size_bytes: Total size of the downloaded files in bytes
            destination: Where the checkpoint was downloaded
        """
        self.checkpoint_path = checkpoint_path
        self.file_size_bytes = file_size_bytes
        self.destination = destination

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON output."""
        result = {
            "checkpoint_path": self.checkpoint_path,
            "destination": self.destination,
        }
        if self.file_size_bytes is not None:
            result["file_size_bytes"] = self.file_size_bytes
        return result

    def get_title(self) -> str | None:
        """Return title for table output."""
        return f"Checkpoint Download: {self.checkpoint_path}"

    def get_table_columns(self) -> List[str]:
        """Return column headers for table output."""
        return ["Property", "Value"]

    def get_table_rows(self) -> List[List[str]]:
        """Return rows for table output."""
        rows = [
            ["Checkpoint Path", self.checkpoint_path],
        ]

        if self.file_size_bytes is not None:
            rows.append(["Total Size", format_size(self.file_size_bytes)])

        if self.destination:
            rows.append(["Downloaded to", self.destination])

        return rows


class CheckpointHubUploadOutput(OutputBase):
    """Output for 'tinker checkpoint push-hf' command."""

    def __init__(
        self,
        checkpoint_path: str,
        repo_id: str,
        revision: str | None = None,
        public: bool | None = None,
    ):
        self.checkpoint_path = checkpoint_path
        self.repo_id = repo_id
        self.revision = revision
        self.public = public

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "checkpoint_path": self.checkpoint_path,
            "repo_id": self.repo_id,
        }
        if self.revision is not None:
            result["revision"] = self.revision
        if self.public is not None:
            result["public"] = self.public
        return result

    def get_title(self) -> str | None:
        return f"Checkpoint Hub Upload: {self.checkpoint_path}"

    def get_table_columns(self) -> List[str]:
        return ["Property", "Value"]

    def get_table_rows(self) -> List[List[str]]:
        rows = [
            ["Checkpoint Path", self.checkpoint_path],
            ["Repo ID", self.repo_id],
        ]
        if self.revision is not None:
            rows.append(["Revision", self.revision])
        if self.public is not None:
            rows.append(["Public", format_bool(self.public)])
        return rows


def get_checkpoint_from_path(client: "RestClient", checkpoint_path: str) -> "Checkpoint":
    """Get checkpoint details from a tinker path.

    Args:
        checkpoint_path: A tinker path like "tinker://run-id/weights/0001"
        client: RestClient instance to use for API calls

    Returns:
        Checkpoint object

    Raises:
        TinkerCliError: If the checkpoint cannot be retrieved
    """
    # Lazy import
    from tinker import ParsedCheckpointTinkerPath

    try:
        parsed = ParsedCheckpointTinkerPath.from_tinker_path(checkpoint_path)

        # Get the checkpoint info
        checkpoints_response = client.list_checkpoints(parsed.training_run_id).result()

        # Find the matching checkpoint
        for ckpt in checkpoints_response.checkpoints:
            if ckpt.tinker_path == checkpoint_path:
                return ckpt

        raise TinkerCliError(f"Checkpoint not found: {checkpoint_path}")

    except ValueError as e:
        raise TinkerCliError(
            f"Invalid checkpoint path: {e}",
            "Checkpoint paths should be in the format: tinker://run-id/weights/0001",
        )
    except TinkerCliError:
        # Re-raise our own errors
        raise
    except Exception as e:
        raise TinkerCliError(f"Failed to retrieve checkpoint: {e}")


def _export_checkpoint_to_hub(
    client: "RestClient",
    tinker_path: str,
    repo_id: str | None,
    *,
    private: bool,
    revision: str | None,
    commit_message: str | None,
    create_pr: bool,
    exist_ok: bool,
    allow_patterns: list[str] | None,
    ignore_patterns: list[str] | None,
    add_model_card: bool,
) -> str:
    # Lazy imports to keep CLI startup fast
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:
        raise TinkerCliError(
            "huggingface_hub is required for this command.",
            "Install it with: pip install huggingface_hub, then run: hf auth login",
        ) from exc

    import json
    import os
    import re
    import tempfile
    from pathlib import Path

    parsed_tinker_path = _parse_downloadable_path(tinker_path)

    api = HfApi()
    try:
        api.whoami()
    except Exception as exc:
        raise TinkerCliError("Not logged in", "Run: hf auth login") from exc

    def _sanitize_repo_name(value: str) -> str:
        safe_chars = []
        for ch in value:
            if ch.isalnum() or ch in {"-", "_", "."}:
                safe_chars.append(ch)
            else:
                safe_chars.append("-")
        name = "".join(safe_chars)
        while "--" in name:
            name = name.replace("--", "-")
        return name.strip("-_ .")

    with tempfile.TemporaryDirectory() as temp_dir:
        extract_dir = Path(temp_dir)
        _download_checkpoint(client, tinker_path, extract_dir, show_progress=False, format="json")

        adapter_config = extract_dir / "adapter_config.json"
        adapter_safetensors = extract_dir / "adapter_model.safetensors"
        adapter_bin = extract_dir / "adapter_model.bin"
        if not adapter_config.exists() or not (
            adapter_safetensors.exists() or adapter_bin.exists()
        ):
            raise TinkerCliError(
                "Checkpoint does not contain a PEFT adapter.",
                "Expected adapter_config.json and adapter_model.safetensors (or adapter_model.bin). "
                "Encrypted (.age) external weights cannot be uploaded.",
            )

        base_model = "unknown"
        lora_rank = None
        train_mlp = None
        train_attn = None
        train_unembed = None
        try:
            weights_info = client.get_weights_info_by_tinker_path(tinker_path).result()
            base_model = weights_info.base_model
            lora_rank = weights_info.lora_rank
            train_mlp = weights_info.train_mlp
            train_attn = weights_info.train_attn
            train_unembed = weights_info.train_unembed
        except Exception:
            pass

        try:
            config_data = json.loads(adapter_config.read_text(encoding="utf-8"))
            if not isinstance(config_data.get("base_model_name_or_path"), str):
                config_data["base_model_name_or_path"] = base_model
                adapter_config.write_text(
                    json.dumps(config_data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )
        except Exception:
            pass

        if repo_id is None:
            base_short = base_model.split("/")[-1] if base_model != "unknown" else "adapter"
            derived = f"tinker-{base_short}-{parsed_tinker_path.training_run_id}"
            repo_id = _sanitize_repo_name(derived)
            if revision is None:
                revision = _sanitize_repo_name(parsed_tinker_path.checkpoint_id.replace("/", "-"))

        readme_path = extract_dir / "README.md"
        if add_model_card and not readme_path.exists():
            tags: List[str] = ["tinker", "peft", "lora"]
            if base_model != "unknown":
                tags.append(f"base_model:adapter:{base_model}")
            model_card = [
                "---",
                f"base_model: {base_model}",
                "library_name: peft",
                "tags:",
            ]
            for tag in tags:
                model_card.append(f"- {tag}")
            model_card.append(f"tinker_path: {tinker_path}")
            model_card.extend(
                [
                    "---",
                    "",
                    "# Tinker LoRA Adapter",
                    "",
                    "This repository contains a LoRA adapter exported from Tinker.",
                    "",
                    "## Usage",
                    "",
                    "```python",
                    "from transformers import AutoModelForCausalLM",
                    "",
                    f'adapter_id = "{repo_id}"',
                    f'base_model = "{base_model}"',
                    "",
                    'model = AutoModelForCausalLM.from_pretrained(adapter_id, device_map="auto")',
                    "```",
                    "",
                    "## Source",
                    "",
                    "```",
                    f"{tinker_path}",
                    "```",
                    "",
                    "## Details",
                    "",
                    f"- Base model: {base_model}",
                ]
            )
            if lora_rank is not None:
                model_card.append(f"- LoRA rank: {lora_rank}")
            if train_mlp is not None or train_attn is not None or train_unembed is not None:
                model_card.append(
                    f"- Trained modules: attn={train_attn}, mlp={train_mlp}, unembed={train_unembed}"
                )
            model_card.append("")
            readme_path.write_text("\n".join(model_card), encoding="utf-8")

        api.create_repo(repo_id=repo_id, private=private, exist_ok=exist_ok)

        def _readme_tinker_path() -> str | None:
            try:
                readme_file = hf_hub_download(
                    repo_id=repo_id,
                    filename="README.md",
                    revision=revision,
                    token=None,
                )
            except Exception:
                return None
            try:
                text = Path(readme_file).read_text(encoding="utf-8", errors="ignore")
            except Exception:
                return None
            match = re.search(r"tinker://[^\s`]+", text)
            return match.group(0) if match else None

        existing_tinker_path = _readme_tinker_path()
        if existing_tinker_path and existing_tinker_path != tinker_path:
            raise TinkerCliError(
                "Repo ID appears to contain a different Tinker checkpoint.",
                f"Found {existing_tinker_path}, expected {tinker_path}.",
            )

        if allow_patterns is None:
            ignore_patterns = list(ignore_patterns) if ignore_patterns else []
            if "checkpoint_complete" not in ignore_patterns:
                ignore_patterns.append("checkpoint_complete")

        api.upload_folder(
            folder_path=os.fspath(extract_dir),
            repo_id=repo_id,
            path_in_repo="",
            revision=revision,
            commit_message=commit_message,
            create_pr=create_pr,
            allow_patterns=list(allow_patterns) if allow_patterns else None,
            ignore_patterns=list(ignore_patterns) if ignore_patterns else None,
        )

    return repo_id


def _parse_downloadable_path(tinker_path: str) -> "ParsedCheckpointTinkerPath":
    from tinker import ParsedCheckpointTinkerPath

    try:
        parsed = ParsedCheckpointTinkerPath.from_tinker_path(tinker_path)
    except ValueError as e:
        raise TinkerCliError(f"Invalid checkpoint path: {e}", _DOWNLOADABLE_PATH_HINT) from e
    return parsed


def _download_checkpoint(
    client: "RestClient",
    tinker_path: str,
    dest_dir,
    *,
    show_progress: bool,
    format: str,
) -> int:
    """Download a training, sampler or external weights checkpoint into dest_dir.

    A training or sampler checkpoint is loaded into a new training run and exported as
    temporary external weights, which are deleted after the download.

    Returns the total number of bytes downloaded.
    """
    if _parse_downloadable_path(tinker_path).checkpoint_type == "external":
        return _download_external_weights(
            client, tinker_path, dest_dir, show_progress=show_progress, format=format
        )

    if format != "json":
        click.echo(
            f"Exporting {tinker_path} as external weights (this starts a training session "
            "on the checkpoint's base model)...",
            err=True,
        )
    service_client = create_service_client()
    status: Literal["success", "errored"] = "errored"
    try:
        training_client = service_client.create_training_client_from_state(
            tinker_path, user_metadata={"created_by": "tinker checkpoint download"}
        ).result()
        export_path = (
            training_client.save_weights_external(
                "download", ttl_seconds=_TEMPORARY_EXPORT_TTL_SECONDS
            )
            .result()
            .path
        )
        try:
            total_size = _download_external_weights(
                client,
                export_path,
                dest_dir,
                show_progress=show_progress,
                format=format,
                renew_ttl_seconds=_TEMPORARY_EXPORT_TTL_SECONDS,
            )
        finally:
            try:
                client.delete_checkpoint_from_tinker_path(export_path).result()
            except Exception as e:
                click.echo(
                    f"Warning: failed to delete the temporary export {export_path} ({e}); "
                    f"it expires in {_TEMPORARY_EXPORT_TTL_SECONDS} seconds.",
                    err=True,
                )
        status = "success"
        return total_size
    finally:
        try:
            service_client.close(status).result()
        except Exception as e:
            # The files are already downloaded, and an earlier error must not be masked.
            click.echo(f"Warning: failed to close the export session ({e}).", err=True)


def _download_external_weights(
    client: "RestClient",
    tinker_path: str,
    dest_dir,
    *,
    show_progress: bool,
    format: str,
    renew_ttl_seconds: int | None = None,
) -> int:
    """Download every file of an external weights checkpoint into dest_dir.

    Re-signs the URLs when they are about to expire. If renew_ttl_seconds is set, the
    checkpoint's TTL is reset to it each time URLs are signed, so it outlives them.

    Returns the total number of bytes downloaded.
    """
    from datetime import UTC, datetime, timedelta

    def sign():
        response = client.get_external_weights_urls(tinker_path).result()
        if renew_ttl_seconds is not None:
            client.set_checkpoint_ttl_from_tinker_path(tinker_path, renew_ttl_seconds).result()
        return response

    response = sign()
    if not response.urls:
        raise TinkerCliError(f"External weights checkpoint has no files: {tinker_path}")

    base = dest_dir.resolve()
    destinations = {}
    for name in response.urls:
        dest = (dest_dir / name).resolve()
        if not dest.is_relative_to(base):
            raise TinkerCliError(
                f"Unsafe file path in checkpoint: {name}",
                "The checkpoint may be corrupted or malicious.",
            )
        destinations[name] = dest

    total_size = 0
    for name, dest in sorted(destinations.items()):
        if datetime.now(UTC) >= response.expires - timedelta(minutes=5):
            response = sign()
        dest.parent.mkdir(parents=True, exist_ok=True)
        total_size += _download_file(
            response.urls[name], dest=dest, label=name, show_progress=show_progress, format=format
        )
    return total_size


def _download_file(
    url: str,
    *,
    dest,
    label: str,
    show_progress: bool,
    format: str,
) -> int:
    import urllib.error
    import urllib.request

    received = 0
    expected: int | None = None
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            content_length = response.headers.get("Content-Length")
            expected = int(content_length) if content_length is not None else None

            if show_progress and format != "json":
                with click.progressbar(
                    length=expected or 0,
                    label=label,
                    show_percent=True,
                    show_pos=True,
                    show_eta=True,
                ) as bar:
                    with open(dest, "wb") as f:
                        while True:
                            chunk = response.read(8192)
                            if not chunk:
                                break
                            f.write(chunk)
                            received += len(chunk)
                            bar.update(len(chunk))
            else:
                with open(dest, "wb") as f:
                    while True:
                        chunk = response.read(8192)
                        if not chunk:
                            break
                        f.write(chunk)
                        received += len(chunk)
    except urllib.error.URLError as e:
        raise TinkerCliError(
            f"Failed to download checkpoint: {e}",
            "Please check your network connection and try again.",
        ) from e
    except IOError as e:
        raise TinkerCliError(
            f"Failed to save checkpoint: {e}",
            f"Please check that you have write permissions to {dest.parent}",
        ) from e

    # urllib returns a short body as EOF instead of raising.
    if expected is not None and received != expected:
        raise TinkerCliError(
            f"Failed to download checkpoint: {label} is incomplete "
            f"({received} of {expected} bytes)",
            "Please check your network connection and try again.",
        )
    return received


# Click command group for checkpoint commands
@click.group()
def cli():
    """Manage checkpoints."""
    pass


@cli.command(name="list")
@click.option("--run-id", help="Training run ID")
@click.option(
    "--limit",
    type=int,
    default=20,
    help="Maximum number of checkpoints to display when listing from all runs (default: 20, use --limit=0 to show all)",
)
@click.pass_obj
@handle_api_errors
def list_checkpoints(cli_context: CLIContext, run_id: str | None, limit: int) -> None:
    """List checkpoints.

    If --run-id is provided, list checkpoints for that specific training run.
    Otherwise, list checkpoints from all recent runs.
    """
    # Get format from context object
    format = cli_context.format

    # Create client
    client = create_rest_client()

    if run_id:
        # List checkpoints for specific run.
        # Note that there's no pagination for listing checkpoints on a single training run.
        response = client.list_checkpoints(run_id).result()

        # Create output object
        output = CheckpointListOutput(checkpoints=response.checkpoints, run_id=run_id)
    else:
        # List checkpoints from all user's training runs using list_user_checkpoints()
        all_checkpoints = []
        offset = 0
        # Fetch in batches of 1000 since the queries are so slow
        BATCH_SIZE = 1000

        # First fetch to get initial data and total count
        first_response = client.list_user_checkpoints(
            limit=min(BATCH_SIZE, limit) if limit > 0 else BATCH_SIZE, offset=0
        ).result()
        all_checkpoints.extend(first_response.checkpoints)
        total_count = (
            first_response.cursor.total_count
            if first_response.cursor
            else len(first_response.checkpoints)
        )

        # Determine target count: either user-specified limit or total available
        target_count = limit if limit > 0 else total_count
        target_count = min(target_count, total_count)  # Can't fetch more than exists

        # If we need to fetch more checkpoints, paginate with a progress bar
        if len(all_checkpoints) < target_count:
            with click.progressbar(
                length=target_count,
                label=f"Fetching {'all' if limit == 0 else str(target_count)} checkpoints",
                show_percent=True,
                show_pos=True,
                show_eta=True,
                hidden=cli_context.format != "table",
            ) as bar:
                bar.update(len(all_checkpoints))

                # Fetch remaining checkpoints in batches
                while len(all_checkpoints) < target_count:
                    offset = len(all_checkpoints)
                    remaining = target_count - len(all_checkpoints)
                    next_batch_size = min(BATCH_SIZE, remaining)

                    response = client.list_user_checkpoints(
                        limit=next_batch_size, offset=offset
                    ).result()
                    all_checkpoints.extend(response.checkpoints)
                    bar.update(len(response.checkpoints))

                    # Break if we got fewer than requested (reached the end)
                    if len(response.checkpoints) < next_batch_size:
                        break

        # Create output object with pagination information
        output = CheckpointListOutput(
            checkpoints=all_checkpoints, total_count=total_count, shown_count=len(all_checkpoints)
        )

    # Print in requested format
    output.print(format=format)


@cli.command()
@click.argument("checkpoint_path")
@click.pass_obj
@handle_api_errors
def info(cli_context: CLIContext, checkpoint_path: str) -> None:
    """Show details of a specific checkpoint.

    CHECKPOINT_PATH must be a tinker path (e.g., tinker://run-id/weights/0001).
    """
    # Get format from context object
    format = cli_context.format

    # Validate it's a tinker path
    if not checkpoint_path.startswith("tinker://"):
        raise TinkerCliError(
            f"Invalid checkpoint path: {checkpoint_path}",
            "Checkpoint path must be in the format: tinker://run-id/weights/0001",
        )

    # Lazy import
    from tinker import ParsedCheckpointTinkerPath

    client = create_rest_client()
    checkpoint = get_checkpoint_from_path(client, checkpoint_path)

    # Fetch training run for additional info (like LoRA rank)
    parsed = ParsedCheckpointTinkerPath.from_tinker_path(checkpoint_path)
    training_run = client.get_training_run(parsed.training_run_id).result()

    # Create output object
    output = CheckpointInfoOutput(checkpoint=checkpoint, training_run=training_run)

    # Print in requested format
    output.print(format=format)


@cli.command()
@click.argument("checkpoint_path")
@click.pass_obj
@handle_api_errors
def publish(cli_context: CLIContext, checkpoint_path: str) -> None:
    """Publish a checkpoint to make it publicly accessible.

    CHECKPOINT_PATH must be a tinker path (e.g., tinker://run-id/weights/0001).
    Only the owner of the training run can publish checkpoints.
    """
    # Validate it's a tinker path
    if not checkpoint_path.startswith("tinker://"):
        raise TinkerCliError(
            f"Invalid checkpoint path: {checkpoint_path}",
            "Checkpoint path must be in the format: tinker://run-id/weights/0001",
        )

    # Create client and publish
    client = create_rest_client()
    client.publish_checkpoint_from_tinker_path(checkpoint_path).result()


@cli.command()
@click.argument("checkpoint_path")
@click.pass_obj
@handle_api_errors
def unpublish(cli_context: CLIContext, checkpoint_path: str) -> None:
    """Unpublish a checkpoint to make it private again.

    CHECKPOINT_PATH must be a tinker path (e.g., tinker://run-id/weights/0001).
    Only the owner of the training run can unpublish checkpoints.
    """
    # Validate it's a tinker path
    if not checkpoint_path.startswith("tinker://"):
        raise TinkerCliError(
            f"Invalid checkpoint path: {checkpoint_path}",
            "Checkpoint path must be in the format: tinker://run-id/weights/0001",
        )

    # Create client and unpublish
    client = create_rest_client()
    client.unpublish_checkpoint_from_tinker_path(checkpoint_path).result()


@cli.command(name="set-ttl")
@click.argument("checkpoint_path")
@click.option("--ttl", type=int, default=None, help="TTL in seconds (1 hour to 10 years)")
@click.option("--remove", is_flag=True, help="Remove the expiration from the checkpoint")
@click.pass_obj
@handle_api_errors
def set_ttl(cli_context: CLIContext, checkpoint_path: str, ttl: int | None, remove: bool) -> None:
    """Set or remove the TTL (time-to-live) on a checkpoint.

    CHECKPOINT_PATH must be a tinker path (e.g., tinker://run-id/weights/0001).
    Only the owner of the training run can modify checkpoint TTL.

    Use --ttl to set an expiration (in seconds from now), or --remove to clear it.
    """
    if not checkpoint_path.startswith("tinker://"):
        raise TinkerCliError(
            f"Invalid checkpoint path: {checkpoint_path}",
            "Checkpoint path must be in the format: tinker://run-id/weights/0001",
        )

    if ttl is None and not remove:
        raise TinkerCliError(
            "Must specify either --ttl <seconds> or --remove",
            "Use --ttl to set an expiration or --remove to clear it",
        )

    if ttl is not None and remove:
        raise TinkerCliError(
            "Cannot specify both --ttl and --remove",
            "Use --ttl to set an expiration or --remove to clear it",
        )

    ttl_seconds: int | None = None if remove else ttl

    client = create_rest_client()
    client.set_checkpoint_ttl_from_tinker_path(checkpoint_path, ttl_seconds).result()


def _parse_date(value: str) -> "datetime":
    """Parse an ISO 8601 date or datetime string to a timezone-aware datetime.

    Accepts: 2024-01-01, 2024-01-01T12:00:00, 2024-01-01T12:00:00Z,
    2024-01-01T12:00:00+00:00. Date-only values are treated as midnight UTC.
    """
    from datetime import UTC, datetime

    value = value.strip()
    # Python < 3.11 doesn't handle trailing 'Z' in fromisoformat
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        raise TinkerCliError(
            f"Invalid date: {value}",
            "Use ISO 8601 format: 2024-01-01, 2024-01-01T12:00:00Z",
        )
    # Assume UTC if no timezone provided
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt


_CHECKPOINT_TYPE_MAP = {
    "weights": "training",
    "sampler_weights": "sampler",
    "external_weights": "external",
    "training": "training",
    "sampler": "sampler",
    "external": "external",
}


def _filter_checkpoints(
    checkpoints: "List[Checkpoint]",
    checkpoint_type: str | None,
    before: "datetime | None",
    after: "datetime | None",
) -> "List[Checkpoint]":
    """Filter checkpoints by type, before date, and/or after date."""
    filtered = checkpoints
    if checkpoint_type:
        mapped_type = _CHECKPOINT_TYPE_MAP.get(checkpoint_type)
        if mapped_type is None:
            raise TinkerCliError(
                f"Invalid checkpoint type: {checkpoint_type}",
                "Valid types: weights, sampler_weights, external_weights",
            )
        filtered = [c for c in filtered if c.checkpoint_type == mapped_type]
    if before is not None:
        filtered = [c for c in filtered if c.time < before]
    if after is not None:
        filtered = [c for c in filtered if c.time > after]
    return filtered


def _confirm_deletion(paths: "List[str]", checkpoints: "List[Checkpoint] | None" = None) -> bool:
    """Show deletion summary and prompt for confirmation. Returns True if confirmed."""
    count = len(paths)
    if checkpoints is not None:
        total_size = sum(c.size_bytes or 0 for c in checkpoints)
        click.echo(f"Will delete {count} checkpoint(s):")
        for ckpt in checkpoints:
            size_str = format_size(ckpt.size_bytes) if ckpt.size_bytes is not None else "N/A"
            time_str = format_timestamp(ckpt.time)
            click.echo(f"  - {ckpt.tinker_path} ({size_str}, created {time_str})")
        click.echo(f"\nTotal size: {format_size(total_size)}")
    else:
        click.echo(f"Will delete {count} checkpoint(s):")
        for path in paths:
            click.echo(f"  - {path}")
        click.echo()
    click.echo("WARNING: This action is permanent and cannot be undone.")
    return click.confirm(f"Are you sure you want to delete {count} checkpoint(s)?")


_DELETE_CONCURRENCY = 32


def _delete_one(client: "RestClient", path: str) -> "tuple[str, str] | None":
    """Delete a single checkpoint. Returns (path, error) on failure, None on success."""
    try:
        client.delete_checkpoint_from_tinker_path(path).result()
        return None
    except Exception as e:
        return (path, str(e))


def _delete_paths(
    client: "RestClient",
    paths: "List[str]",
    format: str,
) -> None:
    """Delete a list of tinker paths concurrently and print results."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    deleted_count = 0
    failed: "List[tuple[str, str]]" = []
    with (
        ThreadPoolExecutor(max_workers=_DELETE_CONCURRENCY) as pool,
        click.progressbar(
            length=len(paths),
            label="Deleting checkpoints",
            show_percent=True,
            show_pos=True,
            hidden=format != "table",
        ) as bar,
    ):
        futures = {pool.submit(_delete_one, client, p): p for p in paths}
        for future in as_completed(futures):
            result = future.result()
            if result is None:
                deleted_count += 1
            else:
                failed.append(result)
            bar.update(1)

    if format == "json":
        import json

        click.echo(
            json.dumps(
                {
                    "deleted_count": deleted_count,
                    "failed": [{"tinker_path": p, "error": e} for p, e in failed],
                }
            )
        )
    else:
        click.echo(f"Deleted {deleted_count} checkpoint(s)")
        if failed:
            click.echo(f"Failed to delete {len(failed)} checkpoint(s):")
            for path, error in failed:
                click.echo(f"  - {path}: {error}")


@cli.command()
@click.argument("checkpoint_paths", nargs=-1, required=False)
@click.option("--run-id", default=None, help="Delete all checkpoints for a training run")
@click.option(
    "--type", "checkpoint_type", default=None, help="Filter by type: weights or sampler_weights"
)
@click.option(
    "--before",
    default=None,
    help="Filter: created before date in UTC (ISO 8601, e.g. 2024-01-01, 2024-01-01T08:00:00Z)",
)
@click.option(
    "--after",
    default=None,
    help="Filter: created after date in UTC (ISO 8601, e.g. 2024-01-01, 2024-01-01T08:00:00Z)",
)
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation prompt")
@click.pass_obj
@handle_api_errors
def delete(
    cli_context: CLIContext,
    checkpoint_paths: tuple[str, ...],
    run_id: str | None,
    checkpoint_type: str | None,
    before: str | None,
    after: str | None,
    yes: bool,
) -> None:
    """Delete one or more checkpoints permanently.

    Delete by explicit paths:

        tinker checkpoint delete tinker://run-id/weights/0001 tinker://run-id/weights/0002

    Delete all checkpoints for a training run:

        tinker checkpoint delete --run-id <run-id>

    Delete with filters:

        tinker checkpoint delete --run-id <run-id> --type weights --before 2024-06-01

    Delete checkpoints in a date range:

        tinker checkpoint delete --run-id <run-id> --after 2024-01-01 --before 2024-02-01

    Dates are interpreted as UTC. Use full ISO 8601 datetime for precision:

        tinker checkpoint delete --run-id <run-id> --before 2024-06-01T08:00:00Z

    Only the owner of the training run can delete checkpoints.

    WARNING: This action is permanent and cannot be undone.
    """
    if not checkpoint_paths and not run_id:
        raise TinkerCliError(
            "Must specify checkpoint paths or --run-id",
            "Examples:\n"
            "  tinker checkpoint delete tinker://run-id/weights/0001\n"
            "  tinker checkpoint delete --run-id <run-id>\n"
            "  tinker checkpoint delete --run-id <run-id> --type weights --before 2024-06-01",
        )

    if checkpoint_paths and run_id:
        raise TinkerCliError(
            "Cannot specify both checkpoint paths and --run-id",
            "Use either explicit paths or --run-id with optional filters",
        )

    has_filters = checkpoint_type or before or after
    if has_filters and not run_id:
        raise TinkerCliError(
            "--type, --before, and --after require --run-id",
            "Example: tinker checkpoint delete --run-id <run-id> --type weights --before 2024-06-01",
        )

    client = create_rest_client()

    if run_id:
        before_dt = _parse_date(before) if before else None
        after_dt = _parse_date(after) if after else None
        response = client.list_checkpoints(run_id).result()
        checkpoints = _filter_checkpoints(
            response.checkpoints, checkpoint_type, before_dt, after_dt
        )

        if not checkpoints:
            click.echo(f"No checkpoints found for run {run_id} matching filters")
            return

        paths_to_delete = [c.tinker_path for c in checkpoints]
        if not yes and not _confirm_deletion(paths_to_delete, checkpoints):
            click.echo("Deletion cancelled.")
            return
    else:
        for path in checkpoint_paths:
            if not path.startswith("tinker://"):
                raise TinkerCliError(
                    f"Invalid checkpoint path: {path}",
                    "Checkpoint path must be in the format: tinker://run-id/weights/0001",
                )
        paths_to_delete = list(checkpoint_paths)
        if not yes and not _confirm_deletion(paths_to_delete):
            click.echo("Deletion cancelled.")
            return

    _delete_paths(client, paths_to_delete, cli_context.format)


@cli.command()
@click.argument("checkpoint_path")
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    help="Parent directory for extracted checkpoint (default: current directory)",
)
@click.option(
    "--force",
    is_flag=True,
    help="Overwrite existing directory if it exists",
)
@click.pass_obj
@handle_api_errors
def download(
    cli_context: CLIContext,
    checkpoint_path: str,
    output: str | None,
    force: bool,
) -> None:
    """Download a training, sampler or external weights checkpoint.

    CHECKPOINT_PATH must be a training checkpoint path
    (e.g., tinker://run-id/weights/final, from TrainingClient.save_state()), a
    sampler checkpoint path (e.g., tinker://run-id/sampler_weights/final, from
    TrainingClient.save_weights_for_sampler()) or an external weights path
    (e.g., tinker://run-id/external_weights/final, from
    TrainingClient.save_weights_external()). A training or sampler checkpoint is
    exported through a temporary external weights checkpoint, which starts a
    training session on its base model; the export is deleted after the download.

    Downloads the checkpoint files into a dedicated directory named after the
    checkpoint ID. Files of an age-encrypted checkpoint keep their .age suffix;
    decrypt them with `age -d`. If the target directory already exists, the
    command will fail unless --force is specified.

    Examples:

        # Creates ./run-123_weights_final/ with checkpoint files
        tinker checkpoint download tinker://run-123/weights/final

        # Creates ./run-123_sampler_weights_final/ with checkpoint files
        tinker checkpoint download tinker://run-123/sampler_weights/final

        # Creates ./models/run-123_external_weights_final/ with checkpoint files
        tinker checkpoint download tinker://run-123/external_weights/final --output ./models/

        # Overwrites existing ./run-123_weights_final/ directory
        tinker checkpoint download tinker://run-123/weights/final --force
    """
    # Lazy imports to maintain fast CLI startup
    import shutil
    from pathlib import Path

    _parse_downloadable_path(checkpoint_path)
    format = cli_context.format

    if output:
        output_dir = Path(output)
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_dir = Path.cwd()

    checkpoint_id = checkpoint_path.replace("tinker://", "").replace("/", "_")
    target_path = output_dir / checkpoint_id

    if target_path.exists():
        if force:
            shutil.rmtree(target_path)
        else:
            raise TinkerCliError(
                f"Target directory already exists: {target_path}",
                "Use --force to overwrite or choose a different output directory.",
            )

    client = create_rest_client()
    target_path.mkdir(parents=True)
    try:
        total_size = _download_checkpoint(
            client, checkpoint_path, target_path, show_progress=True, format=format
        )
    except BaseException:
        shutil.rmtree(target_path, ignore_errors=True)
        raise

    output_obj = CheckpointDownloadOutput(
        checkpoint_path=checkpoint_path,
        file_size_bytes=total_size if total_size > 0 else None,
        destination=str(target_path),
    )
    output_obj.print(format=format)


@cli.command(name="push-hf")
@click.argument("checkpoint_path")
@click.option(
    "--repo",
    "-r",
    "repo_id",
    type=str,
    default=None,
    help="Hugging Face repo ID (e.g., username/my-lora-adapter). If omitted, derive from run.",
)
@click.option(
    "--public",
    is_flag=True,
    help="Create or upload to a public repo (default: private).",
)
@click.option(
    "--revision",
    type=str,
    default=None,
    help="Target branch/revision to upload to (optional).",
)
@click.option(
    "--commit-message",
    type=str,
    default=None,
    help="Commit message for the upload (optional).",
)
@click.option(
    "--create-pr",
    is_flag=True,
    help="Create a pull request instead of pushing to the main branch.",
)
@click.option(
    "--allow-pattern",
    "allow_patterns",
    multiple=True,
    help="Only upload files matching this pattern (can be repeated).",
)
@click.option(
    "--ignore-pattern",
    "ignore_patterns",
    multiple=True,
    help="Skip files matching this pattern (can be repeated).",
)
@click.option(
    "--no-model-card",
    is_flag=True,
    help="Do not create a README.md model card if one is missing.",
)
@click.pass_obj
@handle_api_errors
def push_hf(
    cli_context: CLIContext,
    checkpoint_path: str,
    repo_id: str | None,
    public: bool,
    revision: str | None,
    commit_message: str | None,
    create_pr: bool,
    allow_patterns: tuple[str, ...],
    ignore_patterns: tuple[str, ...],
    no_model_card: bool,
) -> None:
    """Upload a checkpoint to the Hugging Face Hub as a PEFT adapter.

    CHECKPOINT_PATH must be a training (tinker://run-id/weights/final), sampler
    (tinker://run-id/sampler_weights/final) or external weights
    (tinker://run-id/external_weights/final) checkpoint path.
    """
    client = create_rest_client()
    repo_id_out = _export_checkpoint_to_hub(
        client,
        checkpoint_path,
        repo_id,
        private=not public,
        revision=revision,
        commit_message=commit_message,
        create_pr=create_pr,
        exist_ok=True,
        allow_patterns=list(allow_patterns) if allow_patterns else None,
        ignore_patterns=list(ignore_patterns) if ignore_patterns else None,
        add_model_card=not no_model_card,
    )

    output_obj = CheckpointHubUploadOutput(
        checkpoint_path=checkpoint_path,
        repo_id=repo_id_out,
        revision=revision,
        public=public,
    )
    output_obj.print(format=cli_context.format)
