/*************************************************************************
 * Windows stub implementations for symbols provided on Linux by
 * plugin/, ras/, and gin/ subdirectories. Built only when NCCL_OS_WINDOWS.
 *************************************************************************/

#if defined(NCCL_OS_WINDOWS)

#include "nccl.h"
#include "comm.h"
#include "checks.h"
#include "ras.h"
#include "progress_monitor.h"
#include "profiler.h"
#include "env.h"
#include "tuner.h"
#include "gin/gin_host_win_stub.h"
#include "dev_runtime.h"
#include "rma.h"
#include "device.h"

#include <cstring>
#include <cstdlib>

/* --------------------------------------------------------------------------
 * RAS (Linux-only) stubs
 * -------------------------------------------------------------------------- */
ncclResult_t ncclRasInit(struct rasRankInit* myRank) {
  (void)myRank;
  return ncclSuccess;
}

ncclResult_t ncclRasCommInit(struct ncclComm* comm) {
  (void)comm;
  return ncclSuccess;
}

ncclResult_t ncclRasAddRanks(struct rasRankInit* ranks, int nranks) {
  (void)ranks;
  (void)nranks;
  return ncclSuccess;
}

ncclResult_t ncclRunDiagnostics(struct ncclComm* comm) {
  (void)comm;
  return ncclSuccess;
}

ncclResult_t ncclRunRasDiagnostics(struct ncclComm* comm) {
  (void)comm;
  return ncclSuccess;
}

ncclResult_t ncclRasCommFini(const struct ncclComm* comm) {
  (void)comm;
  return ncclSuccess;
}

ncclResult_t ncclProgressCounterMonitorInit(struct ncclComm* comm) {
  comm->nextProgressRegistration = nullptr;
  return ncclSuccess;
}

ncclResult_t ncclProgressCounterMonitorDestroy(struct ncclComm* comm) {
  comm->nextProgressRegistration = nullptr;
  return ncclSuccess;
}

void ncclProgressCounterMarkUninstrumented(struct ncclComm* comm, int func) {
  (void)comm;
  (void)func;
}

/* --------------------------------------------------------------------------
 * Env plugin stubs
 * -------------------------------------------------------------------------- */
ncclResult_t ncclInitEnv(void) {
  return ncclSuccess;
}

bool ncclEnvPluginInitialized(void) {
  return false;
}

ncclResult_t ncclEnvPluginInit(void) {
  return ncclSuccess;
}

const char* ncclEnvPluginGetEnv(const char* name) {
  return std::getenv(name);
}

/* --------------------------------------------------------------------------
 * GIN additional stubs (GetGinType, ConnectOnce, Register, etc.)
 * -------------------------------------------------------------------------- */

/* GIN requirement/create stubs (implemented in gin_barrier.cc and gin_scratch.cc on Linux only) */
ncclResult_t ncclGinBarrierCreateRequirement(ncclComm_t comm, ncclTeam_t team, int nBarriers,
                                             ncclGinBarrierHandle_t* outHandle, ncclDevResourceRequirements_t* outReq) {
  (void)comm;
  (void)team;
  (void)nBarriers;
  (void)outHandle;
  memset(outReq, 0, sizeof(*outReq));
  return ncclSuccess;
}

ncclResult_t ncclGinOutboxCreateRequirement(int nBlocks, int size_log2, ncclGinOutboxHandle* outHandle,
                                            ncclDevResourceRequirements_t* outReq) {
  (void)nBlocks;
  (void)size_log2;
  (void)outHandle;
  memset(outReq, 0, sizeof(*outReq));
  return ncclSuccess;
}

ncclResult_t ncclGinInboxA2ACreateRequirement(ncclTeam peers, int nBlocks, int size_log2,
                                              ncclGinInboxA2AHandle* outHandle, ncclDevResourceRequirements_t* outReq) {
  (void)peers;
  (void)nBlocks;
  (void)size_log2;
  (void)outHandle;
  memset(outReq, 0, sizeof(*outReq));
  return ncclSuccess;
}

ncclResult_t ncclGetGinType(struct ncclComm* comm, ncclGinType_t* ginType) {
  (void)comm;
  *ginType = (ncclGinType_t)0;  /* NCCL_GIN_TYPE_NONE */
  return ncclSuccess;
}

ncclResult_t ncclGetRailedGinType(struct ncclComm* comm, ncclGinType_t* ginType) {
  (void)comm;
  *ginType = (ncclGinType_t)0;  /* NCCL_GIN_TYPE_NONE */
  return ncclSuccess;
}

ncclResult_t ncclGinConnectOnce(struct ncclComm* comm) {
  (void)comm;
  return ncclSuccess;
}

ncclResult_t ncclGinDevCommSetup(struct ncclComm* comm, struct ncclDevCommRequirements const* reqs,
                                 struct ncclDevResourceRequirements* resReqs,
                                 struct ncclGinBarrierReq const* barrierReqs, int nBarrierReqs,
                                 struct ncclDevComm* devComm, uint32_t deviceCodeVersion,
                                 struct ncclDevCommCompat const* devCompat) {
  (void)comm;
  (void)reqs;
  (void)resReqs;
  (void)barrierReqs;
  (void)nBarrierReqs;
  (void)devComm;
  (void)deviceCodeVersion;
  (void)devCompat;
  return ncclSuccess;
}

ncclResult_t ncclGinDevCommFree(struct ncclComm* comm, struct ncclDevComm const* devComm) {
  (void)comm;
  (void)devComm;
  return ncclSuccess;
}

ncclResult_t ncclGinRegister(struct ncclComm* comm, void* address, size_t size,
                             void* ginHostWins[NCCL_GIN_MAX_CONNECTIONS * NCCL_GIN_MAX_ACTIVE_BACKENDS],
                             ncclGinWindow_t ginDevWins[NCCL_GIN_MAX_CONNECTIONS * NCCL_GIN_MAX_ACTIVE_BACKENDS],
                             int winFlags, bool multiSegment, int memType) {
  (void)comm;
  (void)address;
  (void)size;
  (void)ginHostWins;
  (void)ginDevWins;
  (void)winFlags;
  (void)multiSegment;
  (void)memType;
  return ncclSuccess;
}

ncclResult_t ncclGinDeregister(struct ncclComm* comm,
                               void* ginHostWins[NCCL_GIN_MAX_CONNECTIONS * NCCL_GIN_MAX_ACTIVE_BACKENDS]) {
  (void)comm;
  (void)ginHostWins;
  return ncclSuccess;
}

ncclResult_t ncclGinGetDevCount(int ginPluginIndex, int* nPhysDev, int* nVirtDev) {
  (void)ginPluginIndex;
  *nPhysDev = 0;
  *nVirtDev = 0;
  return ncclSuccess;
}

/* --------------------------------------------------------------------------
 * Param stubs (defined in socket.cc / net_ib / gin on Linux; not built on Windows)
 * -------------------------------------------------------------------------- */
int ncclParamPollTimeOut(void) {
  return 0;
}

int ncclParamRetryTimeOut(void) {
  return 100;
}

long ncclParamRetryCnt(void) {
  return 34;
}

int ncclParamSocketMaxRecvBuff(void) {
  return -1;
}

int ncclParamSocketMaxSendBuff(void) {
  return -1;
}

int64_t ncclParamIbDataDirect(void) {
  return 0;
}

int64_t ncclParamGinEnable(void) {
  return 0;
}

int64_t ncclParamRasDiagnostics() {
  return 0;
}

int64_t ncclParamRasEnable() {
  return 0;
}

int64_t ncclParamDiagnostics() {
  return 0;
}

/* --------------------------------------------------------------------------
 * Profiler plugin stubs and globals
 * -------------------------------------------------------------------------- */
thread_local ncclProfilerApiState_t ncclProfilerApiState = {};

int ncclProfilerEventMask = 0;

int ncclProfilerCurrentEventMask(void) {
  return 0;
}

bool ncclProfilerPluginLoaded(void) {
  return false;
}

uint8_t ncclProfilerDeviceMode(int eActivationMask) {
  (void)eActivationMask;
  return ncclDevProfilerModeNone;
}

ncclResult_t ncclProfilerPluginInit(struct ncclComm* comm) {
  (void)comm;
  return ncclSuccess;
}

ncclResult_t ncclProfilerPluginFinalize(struct ncclComm* comm) {
  (void)comm;
  return ncclSuccess;
}

ncclResult_t ncclProfilerStartGroupApiEvent(struct ncclInfo* info, bool isGraphCaptured) {
  (void)info;
  (void)isGraphCaptured;
  return ncclSuccess;
}

ncclResult_t ncclProfilerStopGroupApiEvent(void) {
  return ncclSuccess;
}

ncclResult_t ncclProfilerRecordGroupApiEventState(ncclProfilerEventState_t eState) {
  (void)eState;
  return ncclSuccess;
}

ncclResult_t ncclProfilerStartP2pApiEvent(struct ncclInfo* info, bool isGraphCaptured) {
  (void)info;
  (void)isGraphCaptured;
  return ncclSuccess;
}

ncclResult_t ncclProfilerStopP2pApiEvent(void) {
  return ncclSuccess;
}

ncclResult_t ncclProfilerStartCollApiEvent(struct ncclInfo* info, bool isGraphCaptured) {
  (void)info;
  (void)isGraphCaptured;
  return ncclSuccess;
}

ncclResult_t ncclProfilerStopCollApiEvent(void) {
  return ncclSuccess;
}

ncclResult_t ncclApiProfilerStart(struct ncclApiProfiler* profiler) {
  (void)profiler;
  return ncclSuccess;
}

ncclResult_t ncclApiProfilerStop(struct ncclApiProfiler* profiler) {
  (void)profiler;
  return ncclSuccess;
}

ncclResult_t ncclProfilerStartKernelLaunchEvent(struct ncclKernelPlan* plan, cudaStream_t stream) {
  (void)plan;
  (void)stream;
  return ncclSuccess;
}

ncclResult_t ncclProfilerStopKernelLaunchEvent(struct ncclKernelPlan* plan) {
  (void)plan;
  return ncclSuccess;
}

ncclResult_t ncclProfilerStartGroupEvent(struct ncclKernelPlan* plan) {
  (void)plan;
  return ncclSuccess;
}

ncclResult_t ncclProfilerStopGroupEvent(struct ncclKernelPlan* plan) {
  (void)plan;
  return ncclSuccess;
}

ncclResult_t ncclProfilerStartTaskEvents(struct ncclKernelPlan* plan) {
  (void)plan;
  return ncclSuccess;
}

ncclResult_t ncclProfilerStopTaskEvents(struct ncclKernelPlan* plan) {
  (void)plan;
  return ncclSuccess;
}

ncclResult_t ncclProfilerAddPidToProxyOp(struct ncclProxyOp* op) {
  (void)op;
  return ncclSuccess;
}

ncclResult_t ncclProfilerStartProxyOpEvent(int sub, struct ncclProxyArgs* args) {
  (void)sub;
  (void)args;
  return ncclSuccess;
}

ncclResult_t ncclProfilerStopProxyOpEvent(int sub, struct ncclProxyArgs* args) {
  (void)sub;
  (void)args;
  return ncclSuccess;
}

ncclResult_t ncclProfilerStartSendProxyStepEvent(int sub, struct ncclProxyArgs* args, int stepId) {
  (void)sub;
  (void)args;
  (void)stepId;
  return ncclSuccess;
}

ncclResult_t ncclProfilerStartRecvProxyStepEvent(int sub, struct ncclProxyArgs* args, int stepId) {
  (void)sub;
  (void)args;
  (void)stepId;
  return ncclSuccess;
}

ncclResult_t ncclProfilerStopProxyStepEvent(int sub, struct ncclProxyArgs* args, int stepId) {
  (void)sub;
  (void)args;
  (void)stepId;
  return ncclSuccess;
}

ncclResult_t ncclProfilerStartProxyCtrlEvent(void* profilerContext, struct ncclProfilerEventRef* eHandle) {
  (void)profilerContext;
  if (eHandle) memset(eHandle, 0, sizeof(*eHandle));
  return ncclSuccess;
}

ncclResult_t ncclProfilerStopProxyCtrlEvent(struct ncclProfilerEventRef* eHandle) {
  (void)eHandle;
  return ncclSuccess;
}

ncclResult_t ncclProfilerStartKernelChEvent(struct ncclProfilerWorkOp* op, uint64_t start) {
  (void)op;
  (void)start;
  return ncclSuccess;
}

ncclResult_t ncclProfilerStopKernelChEvent(struct ncclProfilerWorkOp* op, uint64_t stop) {
  (void)op;
  (void)stop;
  return ncclSuccess;
}

ncclResult_t ncclProfilerRecordProxyOpEventState(int sub, struct ncclProxyArgs* args, ncclProfilerEventState_t eState) {
  (void)sub;
  (void)args;
  (void)eState;
  return ncclSuccess;
}

ncclResult_t ncclProfilerRecordProxyStepEventState(int sub, struct ncclProxyArgs* args, int stepId,
                                                   ncclProfilerEventState_t eState) {
  (void)sub;
  (void)args;
  (void)stepId;
  (void)eState;
  return ncclSuccess;
}

ncclResult_t ncclProfilerRecordProxyCtrlEventState(struct ncclProfilerEventRef* eHandle, int appended,
                                                   ncclProfilerEventState_t eState) {
  (void)eHandle;
  (void)appended;
  (void)eState;
  return ncclSuccess;
}

ncclResult_t ncclProfilerThreadCreate(struct ncclComm* comm, struct ncclComm* parent) {
  (void)comm;
  (void)parent;
  return ncclSuccess;
}

ncclResult_t ncclProfilerThreadDestroy(struct ncclComm* comm) {
  (void)comm;
  return ncclSuccess;
}

ncclResult_t ncclProfilerPostPlanWork(struct ncclComm* comm, struct ncclKernelPlan* plan) {
  (void)comm;
  (void)plan;
  return ncclSuccess;
}

void ncclProfilerReserveSymCounters(struct ncclComm* comm, struct ncclKernelPlan* plan) {
  (void)comm;
  (void)plan;
}

ncclResult_t ncclProfilerSchedPreLaunch(struct ncclSchedProfilerLaunch* launch, cudaStream_t stream) {
  (void)launch;
  (void)stream;
  return ncclSuccess;
}

ncclResult_t ncclProfilerSchedPostLaunch(struct ncclSchedProfilerLaunch* launch, cudaStream_t stream, bool launched) {
  (void)launch;
  (void)stream;
  (void)launched;
  return ncclSuccess;
}

/* CE profiler stubs (ncclCeCollArgs / ncclCeBatchOpsParams forward-declared in profiler.h) */
ncclResult_t ncclProfilerStartCeCollEvent(struct ncclComm* comm, struct ncclCeCollArgs* args, cudaStream_t stream) {
  (void)comm;
  (void)args;
  (void)stream;
  return ncclSuccess;
}

ncclResult_t ncclProfilerStopCeCollEvent(struct ncclComm* comm, struct ncclCeCollArgs* args, cudaStream_t stream) {
  (void)comm;
  (void)args;
  (void)stream;
  return ncclSuccess;
}

ncclResult_t ncclProfilerStartCeSyncEvent(struct ncclComm* comm, struct ncclCeCollArgs* args, cudaStream_t stream,
                                          struct ncclProfilerEventRef* ceSyncHandle) {
  (void)comm;
  (void)args;
  (void)stream;
  if (ceSyncHandle) memset(ceSyncHandle, 0, sizeof(*ceSyncHandle));
  return ncclSuccess;
}

ncclResult_t ncclProfilerStopCeSyncEvent(struct ncclComm* comm, struct ncclProfilerEventRef* ceSyncHandle,
                                         cudaStream_t stream) {
  (void)comm;
  (void)ceSyncHandle;
  (void)stream;
  return ncclSuccess;
}

ncclResult_t ncclProfilerStartCeBatchEvent(struct ncclComm* comm, struct ncclCeCollArgs* args,
                                           struct ncclCeBatchOpsParams* params, cudaStream_t stream,
                                           struct ncclProfilerEventRef* ceBatchHandle) {
  (void)comm;
  (void)args;
  (void)params;
  (void)stream;
  if (ceBatchHandle) memset(ceBatchHandle, 0, sizeof(*ceBatchHandle));
  return ncclSuccess;
}

ncclResult_t ncclProfilerStopCeBatchEvent(struct ncclComm* comm, struct ncclProfilerEventRef* ceBatchHandle,
                                          cudaStream_t stream) {
  (void)comm;
  (void)ceBatchHandle;
  (void)stream;
  return ncclSuccess;
}

/* --------------------------------------------------------------------------
 * Tuner plugin stubs
 * -------------------------------------------------------------------------- */
ncclResult_t ncclTunerPluginLoad(struct ncclComm* comm) {
  (void)comm;
  return ncclSuccess;
}

ncclResult_t ncclTunerPluginUnload(struct ncclComm* comm) {
  (void)comm;
  return ncclSuccess;
}

ncclResult_t ncclTunerOobCreate(struct ncclComm* comm) {
  (void)comm;
  return ncclSuccess;
}

const ncclOob_t* ncclTunerOobGet(struct ncclComm* comm) {
  (void)comm;
  return NULL;
}

void ncclTunerOobAbort(struct ncclComm* comm) {
  (void)comm;
}

ncclResult_t ncclTunerOobDestroy(struct ncclComm* comm) {
  (void)comm;
  return ncclSuccess;
}

/* --------------------------------------------------------------------------
 * GIN (Linux-only) stubs
 * -------------------------------------------------------------------------- */
ncclResult_t ncclGinHostFinalize(struct ncclComm* comm) {
  (void)comm;
  return ncclSuccess;
}

ncclResult_t ncclGinQueryLastError(struct ncclGinState* ginState, bool* hasError) {
  (void)ginState;
  if (hasError) *hasError = false;
  return ncclSuccess;
}

ncclResult_t ncclGinInit(struct ncclComm* comm) {
  (void)comm;
  return ncclSuccess;
}

ncclResult_t ncclGinInitFromParent(struct ncclComm* comm, struct ncclComm* parent) {
  (void)comm;
  (void)parent;
  return ncclSuccess;
}

ncclResult_t ncclGinFinalize(struct ncclComm* comm) {
  (void)comm;
  return ncclSuccess;
}

ncclResult_t ncclGinSetDefaultBackend(struct ncclComm* comm, uint64_t globalBitmask) {
  (void)comm;
  (void)globalBitmask;
  return ncclSuccess;
}

/* --------------------------------------------------------------------------
 * RMA stubs
 * -------------------------------------------------------------------------- */
ncclResult_t ncclRmaInit(struct ncclComm* comm) {
  (void)comm;
  return ncclSuccess;
}
ncclResult_t ncclRmaInitFromParent(struct ncclComm* comm, struct ncclComm* parent) {
  (void)comm;
  (void)parent;
  return ncclSuccess;
}
ncclResult_t ncclRmaGetDevCount(int rmaPluginIndex, int* nPhysDev, int* nVirtDev) {
  (void)rmaPluginIndex;
  if (nPhysDev) *nPhysDev = 0;
  if (nVirtDev) *nVirtDev = -1;
  return ncclSuccess;
}
ncclResult_t ncclRmaFinalize(struct ncclComm* comm) {
  (void)comm;
  return ncclSuccess;
}

#endif /* NCCL_OS_WINDOWS */
