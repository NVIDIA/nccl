# NCCL Runtime Version Detection

Use this flow only when the current directory is not inside an NCCL source
checkout and the user has not supplied `NCCL_VERSION`. It covers both
automatic discovery and an absolute NCCL library path supplied by the user.

1. Use the platform the user stated; otherwise run `uname -s`. Continue only
   on Linux. Otherwise ask for `NCCL_VERSION`.
2. Require `strings` and `file`. If either is unavailable, ask for
   `NCCL_VERSION`; do not substitute another discovery method automatically.
3. If the user supplied an absolute NCCL library path, require it to start
   with `/` and to name a regular file (`test -f -- "<path>"`). Use it as the
   selected path, run `file -- "<path>"`, report its architecture, and
   continue at step 6. If the path is invalid, report why and ask for a
   corrected path or `NCCL_VERSION`.
4. Otherwise require `ldconfig`. If it is unavailable, ask for an absolute
   NCCL library path or `NCCL_VERSION`. Otherwise list the `libnccl.so` and
   `libnccl.so.2` entries from `ldconfig -p` and resolve each to its real
   file; entries resolving to the same file are one candidate. The `ldconfig`
   cache does not include libraries reachable only through `LD_LIBRARY_PATH`.
   Run `file` on each candidate and report its architecture.
5. If no candidate remains, ask for an absolute NCCL library path or
   `NCCL_VERSION`. If several remain, report all of them and ask which applies.
6. For the selected path, run:

   ```sh
   LC_ALL=C strings -d -- "<path>" |
     grep -m 1 -E '^NCCL version [0-9]+\.[0-9]+\.[0-9]+([^[:space:]]*)?$'
   ```

7. Use the first match. If there is none, report it and ask for
   `NCCL_VERSION`.
8. Set:
   - `NCCL_VERSION_RAW` to the complete suffix after `NCCL version `.
   - `NCCL_VERSION_RELEASE` to the leading `MAJOR.MINOR.PATCH`.
   - `NCCL_VERSION_METADATA` to any remaining suffix or build metadata.
   - `NCCL_VERSION=${NCCL_VERSION_RAW}`.
   - `NCCL_DOC_SOURCE=remote`.

Never load a shared library to discover its version. Runtime detection does not
prove that an application's headers, plugins, containers, or processes use the
same NCCL build.
