# RAS sources
set(RAS_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/collectives.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/diagnostics.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/diagnostics_checks_common.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/diagnostics_env.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/diagnostics_gpu.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/diagnostics_net.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/diagnostics_gpunic.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/diagnostics_paths.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/diagnostics_pci.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/diagnostics_xid.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/rasnet.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/peers.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/ras.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/ras_param.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/client_support.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/progress_monitor.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/progress_diagnostics.cc
)

# Add RAS sources to parent scope
set(RAS_SOURCES ${RAS_SOURCES} PARENT_SCOPE)
