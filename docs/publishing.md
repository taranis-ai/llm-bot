# Build and publish

[Back to README](../README.md)

Run these commands from the repository root.

From a clean `X.Y.Z` release tag and an empty `dist/` directory:

```bash
./scripts/check.sh
uv build --no-sources
uvx twine check --strict dist/*
uv publish dist/*
```

Authenticate with `UV_PUBLISH_TOKEN`; use `--publish-url <upload-endpoint>` for
another registry. The [release workflow](../.github/workflows/release.yml) releases
images and the PyPI package on tag pushes; see [PyPI setup](agents/development-workflow.md#packaging-and-release).

## Eval images (taranis-eval)

The [eval-image workflow](../.github/workflows/eval-image.yml) builds a linux/amd64
image of a single commit and pushes it as
`ghcr.io/taranis-ai/taranis-llm-bot:sha-<full commit sha>`. It runs on every
pull request (building the PR head commit) and manually via *Run workflow* with a
branch, tag or full commit SHA as `ref`. It never moves `latest`, `stable` or
release tags. taranis-eval uses these images to compare a branch against a release.
