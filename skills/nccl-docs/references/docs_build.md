# Building NCCL Documentation

Use this procedure only when `NCCL_DOC_SOURCE=local`, local RST is available,
the user requests a build, and the user explicitly consents to all listed
effects.

Before running anything, state that the process:

- writes a temporary directory;
- creates a Python virtual environment;
- downloads and installs dependencies;
- executes the repository Makefile and Sphinx configuration.

List these commands and obtain explicit consent:

```sh
NCCL_DOC_BUILD="$(mktemp -d /tmp/nccl-docs.XXXXXX)"
python3 -m venv "${NCCL_DOC_BUILD:?}/venv"
"${NCCL_DOC_BUILD:?}/venv/bin/python" -m pip install \
  -r "${NCCL_REPO_ROOT}/docs/userguide/requirements.txt"
PATH="${NCCL_DOC_BUILD:?}/venv/bin:$PATH" \
  make -C "${NCCL_REPO_ROOT}/docs/userguide" \
  BUILDDIR="${NCCL_DOC_BUILD:?}" html SPHINXOPTS=
```

After consent:

1. Run `mktemp` and require `NCCL_DOC_BUILD` to be a nonempty absolute path.
2. Run the commands exactly as listed. `SPHINXOPTS=` intentionally allows
   Sphinx warnings without making them fatal.
3. Require the build command to exit with status 0 and
   `${NCCL_DOC_BUILD:?}/doc/html/index.html` to exist.
4. On success, set `NCCL_DOC_ROOT=${NCCL_DOC_BUILD:?}/doc/html`. If warnings
   occurred, disclose them and cross-check material claims against local RST.
5. On any failure, reject all generated output and continue with local RST.

Do not delete or replace an existing environment.
