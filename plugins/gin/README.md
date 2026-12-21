# GIN Developer Guide

This document is for engineers developing a custom GIN implementation.

## Architecture

NCCL GIN has 2 paths for custom implementation:

* GIN CPU Proxy implementation. Here, NCCL implements the device-side GIN API and
translates GIN requests into host-initiated network operations. Custom implementations only need to
implement the host-side API.
* Full custom backend. This enables GPUDirect-Async implementations on custom networks.
Custom backends implement setup operations via a host-side API and data operations via a device-side API.

The complete architecture looks like this:

<img src="NCCL_Plugin_Architecture.png" alt="NCCL Plugin Architecture" width="60%" />

The CPU Proxy Backend and Host RMA both use the custom `ncclRma` plugin for host-initiated
one-sided operations. Refer to the [RMA Developer Guide](../rma/README.md) for details.

The remainder of this document focuses on the full NCCL GIN custom implementation. The custom
backend in the diagram has two components:

* ncclGin: host-side API. Provided via a plugin loaded at runtime.
* ncclGinApi: device-side API. This code is generally checked into the NCCL repo.

This document uses `ncclImpl` to refer to NCCL's internal (non-customized)
implementations of these APIs. References to `ncclImpl`
are just examples, custom implementations may make other design decisions.

## Plugin architecture

### Plugin name and supporting multiple GIN plugins

When NCCL is initialized, it will look for a `libnccl-gin.so` library and
dynamically load it, then look for symbols inside the library.

The `NCCL_GIN_PLUGIN` environment variable allows users to select one or more
GIN plugins. If set to a bare plugin name such as `mygin`, NCCL can load a
library named `libnccl-gin-mygin.so`. `NCCL_GIN_PLUGIN` can also be set to a
shared library file name or an absolute path to the plugin file. Multiple
plugins can be specified as a comma-separated list.

For example, any of the following can be used to load a plugin:

```shell
export NCCL_GIN_PLUGIN=mygin
export NCCL_GIN_PLUGIN=libnccl-gin-mygin.so
export NCCL_GIN_PLUGIN=/path/to/your/plugin/libnccl-gin-mygin.so
```

Set the `LD_LIBRARY_PATH` to include the plugin directory when using a bare name
or shared library file name:

```shell
export LD_LIBRARY_PATH=/path/to/your/plugin:$LD_LIBRARY_PATH
```

### Struct versioning

Once a library is found, NCCL will look for a symbol named `ncclGinPlugin_vX`,
with `X` increasing over time. The versioning ensures that the plugin and NCCL
core are compatible.

Plugins are encouraged to provide multiple of those symbols, implementing
multiple versions of the NCCL GIN API, so that the same plugin can be compiled
and support a wide range of NCCL versions.

## GIN Concepts

### Core Concepts

**GIN support**

A critical piece of information for NCCL is whether GIN is supported. GIN support
determines whether the Device API can use GIN, and whether NCCL can use internal
kernels that require GIN.

NCCL relies on the plugin to determine if GIN is supported. If the plugin succeeds init,
GIN is considered supported. For this reason, users should add sanity checks to init (not
connect or any other later function) wherever possible. For example, ncclImpl checks for
GDR support in init, and fails if GDR is not available.

**GIN connections and contexts**

A connection is a (src, dst) network device pair. A GIN context is a sub-resource of a
GIN connection; the plugin manages one or more *connections*, each of which has one or
more *contexts*. GIN contexts are allocated in blocks of varying sizes:

<img src="gin_contexts.jpg" width="60%"/>

The primary goal of GIN contexts is to increase network performance by increasing
parallelism, with separate, parallel communication channels, which are independent
from each other ordering-wise. GIN contexts are typically used by different CUDA CTAs
processing data independently. In `ncclImpl`, each GIN context corresponds to a different
queue pair.

Each context manages a fixed number of GIN resources (e.g. counters, signals, barriers).
GIN ordering guarantees apply within a single context. For example, the completion
of a signal guarantees the completion of all previous puts *on the same context*.
For the remainder of this document, you may assume order requirements are per-context.

The number of connections is expected to be very low. As of this writing, the max is
4 and multiple connections are only created if a rank has affinity to multiple network
devices (e.g. dual port NICs). The typical number of contexts is \~4-256, although
nothing prevents applications from creating more or less.

Note: a GIN context is a user-facing concept, but a GIN connection is internal to NCCL
and the plugins. NCCL decides how user contexts map to plugin connections and contexts.

### Operations

**Put/PutValue**
Put moves data from a local source buffer to a (likely remote) target buffer. PutValue places
a value in a target buffer. Puts are not required to be completed in the order they are requested.

A single call to `Put` or `PutValue` may include a signal or counter operation. See below for
more details.

**Get**
Get moves data from a (likely remote) source buffer to a local target buffer. Gets are
not required to be completed in the order they are requested.

**Signal**
Signal increments a target memory address by a fixed value. There are two types of visibility guarantees:
strong and weak. The visibility of a *strong* signal guarantees the completion/visibility of all previous
puts and signals, including the bundled put in the case of put+signal. The visibility of a *weak*
signal guarantees the completion/visibility of the bundled put (in the case of put+signal), but makes
no guarantees on previous puts or previous signals.

**Signal read/wait/reset**
Signals are consumed locally by reading or waiting on their value. `readSignal` returns the
current signal value, while `waitSignal` blocks until the signal meets or exceeds a requested
value. `resetSignal` reinitializes a signal before reuse and must not race with concurrent
signal updates.

**Flush**
Flush ensures all previous operations are locally complete. In the case of gets, flush indicates
the data is visible and ready to use. In the case of puts, flush indicates source buffers are
ready for reuse.

**Counter**
Counter increments a local memory address by a fixed value. The completion/visibility of a counter
guarantees the local completion of a bundled put. It does not guarantee completion at the target,
nor local completion of any previous puts.

## Host-side Plugin (`ncclGin`)

### Lifecycle

NCCL calls `init` when initializing a communicator and passes a plugin-owned
context pointer back to later host-side calls. `init` should validate that the
backend is usable for GIN on the current system and return an error if it is
not. For example, basic requirements such as device availability, required
driver support, and any mandatory GPUDirect capabilities should be checked here
rather than deferred to `listen`, `connect`, or `createContext`.

After `init`, NCCL calls `devices` to determine whether the plugin has usable
GIN devices. If initialization fails or no devices are available, NCCL will not
use that backend for GIN.

NCCL calls `finalize` with the plugin context when the communicator is torn
down. `finalize` should release resources allocated by `init`; resources tied
to later objects are released by their matching teardown calls, such as
`closeListen`, `closeColl`, `destroyContext`, and `deregMrSym`.

### Query properties

GIN plugins expose two property queries. `getProperties` returns an
`ncclNetProperties_t` for a GIN-capable device; this structure is shared with
the network plugin API and is documented in `plugins/net/README.md`.
`getGinProperties` returns GIN-specific capabilities, such as strong signal and
VA signal support, and, from v15, the plugin's barrier preference
(`barrierOptions`). A plugin whose signals are limited can report `NCCL_GIN_BARRIER_SIGNAL_EFFICIENT`, and NCCL's GIN barrier will reduce signal usage (possibly at the cost of performance).
`NCCL_GIN_BARRIER_DEFAULT`, which NCCL also assumes for v14 and older plugins,
keeps NCCL's default barrier. The device code NCCL compiles in for a backend
type must make the same choice, so a new backend that wants the
signal-efficient barrier needs matching NCCL support.

If an application requires a feature that is not supported by a specific backend, NCCL will not use
that backend. NCCL will fall back to a backend that supports the required features, if such a backend is available.
Otherwise, NCCL will fail.

### Connection Setup

One `collComm` is created per GIN connection. A `collComm` manages connections to all
peers. A `collComm` is initialized in several steps:

1) NCCL calls `listen` on all ranks in the communicator. `listen` returns an opaque `listenComm` and `handle`.
2) NCCL exchanges handles among all peers.
3) NCCL calls `connect` on all ranks and includes a list of all peers' handles. `connect` returns an opaque `collComm`.

`ncclImpl` initializes a TCP socket in `listen` and stores it in `listenComm`. The address of the socket is included in `handle` so
that all peers can connect to the socket.

Since v15, `connect` also receives `abortFlag` (may be NULL). It becomes non-zero when the communicator is
aborted; any blocking wait on the `collComm` must then return an error.

### Context Setup

GIN contexts are allocated in blocks via `createContext`. Each block of GIN contexts has a
corresponding opaque `ginCtx` and `ncclNetDeviceHandle_t` defined by the plugin. `ginCtx` is
the host-side descriptor and `ncclNetDeviceHandle_t.handle` is the device-side descriptor.

`createContext` also passes in a `backendVersion`, which allows plugins to check and adapt for
device/host version compatibility or to fail gracefully if there is a version mismatch. See
[Version compatibility](#version-compatibility) below for more details.

### Memory registration

The GIN functions for memory registration are `regMrSym` and `regMrSymDmaBuf`. These functions
are called once per memory region, per connection.

GIN memory registration is symmetric. If a call to `regMrSym` is made on one rank, the plugin may
assume `regMrSym` is called on all ranks. The returned handles should have enough information
for the custom implementation to execute GIN operations on the local buffer and the
remote buffers of all peers.

`regMrSymDmaBuf` is the DMA-BUF variant of `regMrSym`. DMA-BUF is the Linux kernel mechanism
for sharing buffers across device drivers and is the recommended GPUDirect RDMA registration
mechanism over the legacy `nvidia-peermem` kernel module. `regMrSymDmaBuf` registers the same
logical memory region as `regMrSym`, but receives an exported DMA-BUF file descriptor and
offset in addition to the virtual address, size, memory type, and flags. Plugins should use the
DMA-BUF information when their underlying registration path can import memory through DMA-BUF;
otherwise the symmetry and returned handle requirements are the same as `regMrSym`.

Registered memory is referenced via the opaque types `mHandle` and `ginHandle`.
`mHandle` is used for host-side control operations like `deregMr`. `ginHandle`
is used for data operations.

Memory registration also accepts an optional `mrFlags` argument. If memory is registered
with `NCCL_NET_MR_FLAG_FORCE_SO`, the memory region may be used for signal operations.

For GDAKI, `ncclImpl` stores the `ib_mr` in `mHandle` (for deregistration) and rkeys/lkeys
in `ginHandle` (which is allocated on the device by `ncclImpl`). `ncclImpl` does an allgather
in each call to exchange keys among peers. If `NCCL_NET_MR_FLAG_FORCE_SO` is set, `ncclImpl`
forces strict PCIe ordering when registering the mr with the NIC.

### Data operations

GIN data operations are submitted via the device-side backend. Some implementations may
require help from a CPU thread to progress the operations. The plugin exposes a `ginProgress`
function for such cases. This function is operation-independent and is called periodically
regardless of whether a data operation is pending.

`ginProgress` is optional; plugins indicate the need for `ginProgress`
during `connect` via a field in `ncclNetDeviceHandle`.

## Device-side backend (`ncclGinApi`)

### Key Concepts

**ncclGinCtx**

A `ncclGinCtx` contains metadata associated with a GIN context. The most important fields are:

*  `handle`: a pointer to the context block returned by `createContext` via `ncclNetDeviceHandle_t->handle`.
* `contextId`: index within the block for this specific context

**ncclGinWindow**

This is the pointer returned as `ginHandle` in `regMrSym`.

**Coop**

In many places, the backend API supplies a `coop` argument. `coop` specifies the threads
calling/participating in the operation. `coop` can be used for both correctness and performance:
developers must ensure critical sections are executed by just one thread, but may use
multiple threads to parallelize work.

**Signal**

A signal is a 64 bit memory location. There are two kinds: indexed signals and VA signals.
Indexed signals are created by the host when `createContext` is called. The plugin is
responsible for allocating device memory accordingly. A VA signal is an arbitrary window/offset
memory location allocated by the user and registered with NCCL.

All writes to a signal are done via the backend API (e.g. either `ResetSignal` or `Put` (with signal)).
For indexed signals, all reads are done via `GetSignalPtr`, which should return a device-side
address that can be read using CUDA atomic operations (e.g. `cuda::atomic_ref`).

Some backends choose to "reset" indexed signals by caching an offset (the value at the time of reset).
Accordingly, `GetSignalPtr` returns an offset. Backends can return an offset of 0 if `ResetSignal`
actually sets the memory location of the indexed signal to 0.

**Abort flag**

Many blocking functions supply an `abortFlag` argument. When true, the function should return
immediately. The function (and corresponding state) can have undefined behavior if it returns
early due to an abort flag. `abortFlag` may be null, in which case the function should return
only when the requested operation is complete.

**Counter**

A counter is a 64-bit *local* memory location allocated by the custom implementation. All
writes are done via the backend API (e.g. either `ResetCounter` or `Put` (with counter)).
All reads are done via `GetCounterPtr`, which should return a device-side address that can
be read using CUDA atomic operations (e.g. `cuda::atomic_ref`). Similar to signals,
`GetCounterPtr` returns an offset in case backends wish to "reset" counters by caching an offset.

**DescriptorSmem**

`DescriptorSmem` is a 64-byte, user-allocated, shared-memory scratch pad. As an optional
performance improvement, implementations may use this scratch pad instead of reallocating
internal structs on each API call. Users can reuse one `DescriptorSmem` across many
non-overlapping GIN calls, but they do not have to.

**Optimization flags**

GIN exposes several optimization flags in the form of `ncclGinOptFlags`.
The flags include:

* `ncclGinOptFlagsAggregateRequests`. Users specify this flag if more requests are
expected in the near future. Implementations can reduce overhead by delaying some logic
until after the batch is complete. For example, `ncclImpl` skips ringing the doorbell when
this flag is specified (and rings it once for all requests when the flag is no longer specified).
If a user posts N requests, this flag can be used for (N - 1) requests.
However, the Nth request must not use this flag to ensure that the doorbell is rung.

* `ncclGinOptFlagWarp`. All 32 warp lanes post a `put` or `get` together (same peer,
message sizes may differ), so a backend may post them with one cooperative reservation.

## Types summary

Many GIN objects need host and device descriptors. Here is a summary:

| Concept   | Host descriptor     | Host-side pointer to device descriptor       |   Device descriptor |
|---------- |-----------|---------------------------------------|---------------------------------------|
| Context  | ginCtx     | ncclNetDeviceHandle_t->handle    |  ncclGinContext->handle
| Memory region | mHandle  | ginHandle | ncclGinWindow

## Error handling

NCCL GIN should report errors and it should not hang. If there is a network error, at least one side
of the network operation must report the error. Once the error is reported, it is the user's responsibility to
call abort on all ranks. Once abort is called, NCCL GIN must exit any blocking loops.

During host-initiated setup operations, errors can be reported via the return code of the API call.
Blocking calls can exit early by checking the `abortFlag` that is passed during `connect`.

During data operations, all errors must be detectable on the host. Report the error via a function
that is regularly called on the host (`queryLastError` or `progress`). If a device-side operation cannot
complete (and there is no return code), the device should block until the communicator is aborted.

The current design assumes all errors are detectable on the host. If your backend has errors that are only
detectable on the device, let us know. We can add support for calling `ncclDeviceAsyncError` from the
GIN backend.

Any blocking device-side calls should exit immediately when `ncclGinCtx.abortFlag` is true.

## Version compatibility

The version of the device code may diverge from the version of the plugin. This is problematic for
any structs that are shared by the host and device (e.g., contexts, windows). If the size or
format of these structs change across versions, the plugin may allocate and initialize the struct in a
format the device code does not understand.

Backend versions track such incompatibilities. Backend version is a per-backend concept defined in the core NCCL code.
Backends should increment the version each time the format of a struct changes.

NCCL maps the NCCL version (e.g. 2.30.4) to the corresponding backend version and passes the backend
version to the plugin. Plugins can use the backend version in a few ways:

1. Fail on version incompatibility. If `backendVersion` does not match the version of the plugin, fail
gracefully.
2. Implement a compatibility layer. If `backendVersion` is *older* than the version of the plugin,
allocate/initialize the structs according to the format that existed at the time of `backendVersion`.

## Example

`plugins/gin/example` contains a minimal GIN plugin example. It exports the current v15
interface while preserving older example exports for compatibility. Build it with:

```shell
make -C plugins/gin/example
```

### Loading the example plugin

Set the `LD_LIBRARY_PATH` to include the example plugin directory:

```shell
export LD_LIBRARY_PATH=/path/to/nccl/plugins/gin/example:$LD_LIBRARY_PATH
```

Set `NCCL_GIN_PLUGIN` to either the plugin name, the shared library file name, or
the absolute path to the plugin file. Any of the following can work:

```shell
export NCCL_GIN_PLUGIN=example
export NCCL_GIN_PLUGIN=libnccl-gin-example.so
export NCCL_GIN_PLUGIN=/path/to/nccl/plugins/gin/example/libnccl-gin-example.so
```

NCCL will automatically discover and load the plugin based on the exported symbol names.
