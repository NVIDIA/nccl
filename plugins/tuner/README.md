# NCCL Tuner Plugin Development

This directory contains resources and examples for developing NCCL tuner plugins. Tuner plugins allow you to customize NCCL's algorithm and protocol selection behavior to optimize performance for specific workloads and hardware configurations.

## Overview

NCCL tuner plugins provide a way to influence NCCL's automatic algorithm and protocol selection by modifying the cost tables that NCCL uses to make decisions. This allows you to:

- Override default algorithm/protocol combinations for specific collective operations
- Customize tuning based on message size, topology, and other parameters
- Implement sophisticated tuning strategies without recompiling NCCL
- Optimize performance for specific hardware configurations or workloads

## Tuner Plugin Interface

NCCL tuner plugins must implement the `ncclTuner_t` interface defined in `nccl_tuner.h` within `nccl/src/include/plugin`. These definitions have been forked to `tuner.h` in each example plugin, and it is expected that any plugin implementor forks the internal NCCL definitions as well. The current interface includes:

```c
// Initialize the tuner plugin for one rank of a communicator
ncclResult_t (*init)(void** context, uint64_t commId, size_t rank, size_t nRanks, size_t nNodes,
                     ncclDebugLogger_t logFunction, const ncclOob_t* oob,
                     ncclNvlDomainInfo_t* nvlDomainInfo, ncclTunerConstants_t* constants);

// Get and modify collective operation cost information
ncclResult_t (*getCollInfo)(void* context, ncclFunc_t collType, size_t nBytes,
                            int numPipeOps, float** collCostTable, int numAlgo, int numProto,
                            int regBuff, int oobAllowed, int* nChannels);

// Clean up plugin resources
ncclResult_t (*finalize)(void* context);

// Optionally override the chunk size computed by NCCL
ncclResult_t (*getChunkSize)(void* context, ncclFunc_t collType, size_t nBytes,
                             int algo, int proto, int nChannels, size_t* chunkSize);
```

### Consistent Decisions Across Ranks

NCCL creates one tuner instance per rank of every communicator, and the instances run independently. All ranks
must make the same algorithm, protocol, channel count and chunk size decisions, otherwise collectives can hang.
Decisions based only on the arguments NCCL passes, like the collective type, message size or cost table, are
naturally consistent. Decisions based on rank-local data are not.

To keep such decisions consistent, `init` receives `oob`, a set of out-of-band operations among the ranks of the
communicator: `allgather`, `barrier`, `broadcast`, `send` and `recv` (see `tuner_v8.h` for their exact semantics).
The tuner can use them to exchange its local data and apply the same deterministic policy on every rank:

- from `init`;
- from `getCollInfo`, only when `oobAllowed` is nonzero. NCCL sets it when every rank makes the same call in the same
  order. It is zero, for example, under `ncclGroupSimulateEnd`, which only runs on the calling rank;
- from threads the tuner creates, between `init` and `finalize`. Before calling `finalize`, NCCL makes pending and
  future OOB operations fail, so that `finalize` can join these threads.

OOB operations must not be called from `getChunkSize` or `finalize`. They are blocking, so keep them off the
critical path when possible, e.g. by synchronizing periodically and reusing the agreed decisions in between.
If several threads of the tuner use them, every rank must issue the operations in the same order.

## Development Guidelines

### 1. Plugin Structure

A typical tuner plugin should:
- Include the necessary forked NCCL headers (`tuner.h`)
- Implement all required interface functions
- Export the plugin structure with appropriate version
- Handle all input parameters gracefully

### 2. Cost Table Modification

The `getCollInfo` function receives a cost table that maps algorithm/protocol combinations to performance costs. Lower costs indicate preferred combinations. You can:

- Set costs to `0.0` to make combinations highly preferred
- Set costs to `NCCL_ALGO_PROTO_IGNORE` to disable combinations
- Use relative costs to create preferences between options

### 3. Channel Management

The `nChannels` parameter allows you to:
- Set a specific number of channels to use
- Return the original value to preserve NCCL's default behavior
- Implement dynamic channel selection based on message size or topology

### 4. Error Handling

Always return appropriate `ncclResult_t` values:
- `ncclSuccess` for successful or ignored operations
- `ncclInternalError` for plugin-specific errors. Returning an error is only advisable on plugin initialization and destruction, as the penalty users can pay for the overhead of a failed plugin call can be immense.
- Other NCCL error codes as appropriate

## Getting Started

### Option 1: Start with the Example Plugin

If you're new to tuner plugin development, start with the `example/` directory:

```bash
cd example/
make
```

This provides a CSV-based configuration system that you can customize or use as a template.

## Building and Testing

### Build Requirements

- GCC or compatible C compiler
- NCCL headers (included in `nccl/` subdirectories)
- Make

## Option 2: Use the Basic Plugin

For more customized tuning needs, you might want to start with a clean baseline. In that case, base off the basic plugin in the `basic/` directory:

```bash
cd basic/
make
```

### Build Process

Each plugin directory contains a Makefile:

```bash
cd basic/    # or example/
make
```

This generates a shared library (`.so` file) that can be loaded by NCCL.

### Loading the Plugin

Set the `LD_LIBRARY_PATH` to include your plugin directory:

```bash
export LD_LIBRARY_PATH=/path/to/your/plugin:$LD_LIBRARY_PATH
```

Set `NCCL_TUNER_PLUGIN` to either the plugin name, or the absolute path to the plugin file. Any of the below can work:

```bash
export NCCL_TUNER_PLUGIN=example
export NCCL_TUNER_PLUGIN=libnccl-tuner-example.so
export NCCL_TUNER_PLUGIN=/path/to/your/plugin/libnccl-tuner-example.so
```

NCCL will automatically discover and load the plugin based on the exported symbol names.

## Advanced Topics

### Plugin Versioning

NCCL supports multiple plugin interface versions, and looks for the newest one first. Make sure your plugin exports
the version it implements:

```c
const ncclTuner_v8_t ncclTunerPlugin_v8 = {
    .name = "YourPluginName",
    .init = yourInitFunction,
    .getCollInfo = yourGetCollInfoFunction,
    .finalize = yourFinalizeFunction,
    .getChunkSize = yourGetChunkSizeFunction, // or NULL
};
```

A plugin can export several versions to also load with older NCCL releases, as the example plugin does.

### Multi-GPU and Multi-Node Considerations

Your plugin receives topology information (`nRanks`, `nNodes`) during initialization. Use this to:
- Implement topology-aware tuning strategies
- Handle single-node vs. multi-node optimizations differently
- Scale channel counts based on available hardware

### Performance Optimization

- Keep plugin logic lightweight to avoid impacting NCCL performance
- Cache expensive computations when possible
- Use the logging system for debugging but avoid excessive output in production

## Debugging and Logging

Use NCCL's debug logging system:

```bash
export NCCL_DEBUG=INFO    # General information
export NCCL_DEBUG_SUBSYS=TUNING
```

Within your plugin, use the provided `ncclDebugLogger_t` function for consistent logging.

## Best Practices

1. **Test thoroughly**: Verify your plugin works with various message sizes and topologies
2. **Handle edge cases**: Ensure your plugin behaves correctly with unusual input parameters
3. **Document your approach**: Clearly document your tuning strategy and configuration options
4. **Version your plugin**: Use meaningful version numbers and maintain backward compatibility
5. **Performance validation**: Measure the impact of your tuning decisions on real workloads

## Contributing

When developing new tuner plugins:
- Follow the existing code style and structure
- Include comprehensive documentation
- Add example configurations and test cases
- Consider contributing useful plugins back to the community

## Resources

- [NCCL Documentation](https://docs.nvidia.com/deeplearning/nccl/)
- Example plugin implementations in this directory

For questions and support, refer to the NCCL community resources and documentation.
