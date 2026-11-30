// The ffnn dispatcher: one entry point per seam function, routed to the active backend.
//
// The routing is a switch and nothing more. Every backend-specific decision lives in that
// backend's file, so adding ncnn means adding ffnn_ncnn.cpp and one case here -- not
// touching ffpipe, which is the whole point of the seam.
#include "ffnn.h"

#include <cstdlib>
#include <cstring>

#ifndef FF_MEDIATEK_ONLY
#include "ffqnn.h"
#endif

namespace ffnn {

#ifndef FF_MEDIATEK_ONLY
// Implemented in ffnn_qnn.cpp.
bool qnnInit(const InitSpec&);
Handle qnnOpen(const std::string&);
const char* qnnLastError();
DeviceInfo qnnDeviceInfo();
const std::vector<std::string>& qnnChain();
bool qnnVariantPresent(const std::string&);
void qnnUseTier(const std::string&);
const std::string& qnnTier();
#endif

#ifdef FFNN_HAVE_NCNN
// Implemented in ffnn_ncnn.cpp.
bool ncnnInit(const InitSpec&);
Handle ncnnOpen(const std::string&, Placement);
void ncnnRelease(Handle);
bool ncnnExecute(Handle, const std::vector<std::string>&, const std::vector<const float*>&,
                 std::vector<std::vector<float>>&);
std::vector<std::vector<int>> ncnnOutputShapes(Handle);
std::vector<std::string> ncnnInputNames(Handle);
std::vector<std::vector<int>> ncnnInputShapes(Handle);
const char* ncnnLastError();
bool ncnnVariantPresent(const std::string&);
DeviceInfo ncnnDeviceInfo();
void ncnnSetGpuPolicy(GpuPolicy);
void ncnnSetLowMemory(bool);
#endif

namespace {
Backend g_active =
#ifdef FF_MEDIATEK_ONLY
    Backend::Ncnn;
#else
    Backend::Qnn;
#endif
bool g_ready = false;

// ---------------------------------------------------------------------------
// A handle remembers WHICH BACKEND OPENED IT.
// ---------------------------------------------------------------------------
// `release`, `execute` and `outputShapes` used to dispatch on `g_active`, the backend
// active RIGHT NOW. That is correct exactly as long as the backend never changes while a
// handle is alive -- and 0.4.0 adds a developer switch that changes it, so it does not
// hold any more. A QNN handle released while Ncnn is active would have been handed to
// `delete static_cast<Model*>(h)`: a type-confused free of a QNN context, which is a crash
// with no useful stack anywhere near the switch that caused it.
//
// One pointer of overhead per model -- there are seven of them for a whole pipeline -- to
// make the wrong thing unrepresentable rather than merely documented.
struct HandleRec {
  Backend backend;
  Handle inner;
};
}  // namespace

bool init(Backend b, const InitSpec& spec) {
#ifdef FF_MEDIATEK_ONLY
  if (b == Backend::Qnn) return false;
  if (b == Backend::Auto) b = Backend::Ncnn;
#endif
  // Auto is the honest form of the question. Whether the HTP is usable cannot be known
  // before QNN is started, so "probe, then pick" cannot work -- an earlier draft of this
  // file had a preferredBackend() that probed first and reported no-NPU on every device,
  // including the one it was running on.
  if (b == Backend::Auto) {
    // FFBACKEND=ncnn|qnn forces one, for TESTING on a device that has both. Without it the
    // non-Qualcomm path could only ever be exercised on a phone with no Hexagon, which is
    // not the bench -- and an untestable path is an unverified one.
    if (const char* forced = getenv("FFBACKEND")) {
      if (std::strcmp(forced, "ncnn") == 0) return init(Backend::Ncnn, spec);
      if (std::strcmp(forced, "qnn") == 0) return init(Backend::Qnn, spec);
    }
    if (init(Backend::Qnn, spec)) return true;
    return init(Backend::Ncnn, spec);
  }
  g_active = b;
  switch (b) {
#ifndef FF_MEDIATEK_ONLY
    case Backend::Qnn:
      g_ready = qnnInit(spec);
      return g_ready;
#else
    case Backend::Qnn: return false;
#endif
    case Backend::Auto:
      return false;   // handled above; here only to keep the switch exhaustive
    case Backend::Ncnn:
#ifdef FFNN_HAVE_NCNN
      g_ready = ncnnInit(spec);
#else
      // Built without ncnn. Answering "no" is honest and must never fall through to QNN: a
      // caller asking for a CPU backend on a part with no HTP would otherwise be handed a
      // working-looking pipeline that cannot run.
      g_ready = false;
#endif
      return g_ready;
  }
  return false;
}

Backend active() { return g_active; }

Handle open(const std::string& logicalName, Placement p) {
  // Placement is accepted and ignored on QNN rather than rejected: on this backend every
  // graph runs on the HTP, so "pin to CPU" is already satisfied in the only sense that
  // matters -- there is no less-safe unit to be pinned away from.
  if (!g_ready) return nullptr;
  Handle inner = nullptr;
  switch (g_active) {
#ifndef FF_MEDIATEK_ONLY
    case Backend::Qnn: inner = qnnOpen(logicalName); break;
#else
    case Backend::Qnn: return nullptr;
#endif
#ifdef FFNN_HAVE_NCNN
    case Backend::Ncnn: inner = ncnnOpen(logicalName, p); break;
#else
    case Backend::Ncnn: return nullptr;
#endif
    case Backend::Auto: return nullptr;
  }
  if (!inner) return nullptr;
  return new HandleRec{g_active, inner};
}

void release(Handle h) {
  if (!h) return;
  HandleRec* r = static_cast<HandleRec*>(h);
#ifdef FFNN_HAVE_NCNN
  if (r->backend == Backend::Ncnn) ncnnRelease(r->inner);
#ifndef FF_MEDIATEK_ONLY
  else ffqnn::release(r->inner);
#endif
#else
#ifndef FF_MEDIATEK_ONLY
  ffqnn::release(r->inner);
#endif
#endif
  delete r;
}

bool execute(Handle h, const std::vector<std::string>& names,
             const std::vector<const float*>& data,
             std::vector<std::vector<float>>& outs) {
  if (!h) return false;
  HandleRec* r = static_cast<HandleRec*>(h);
#ifdef FFNN_HAVE_NCNN
  if (r->backend == Backend::Ncnn) return ncnnExecute(r->inner, names, data, outs);
#endif
#ifndef FF_MEDIATEK_ONLY
  return ffqnn::execute(r->inner, names, data, outs);
#else
  return false;
#endif
}

std::vector<std::vector<int>> outputShapes(Handle h) {
  if (!h) return {};
  HandleRec* r = static_cast<HandleRec*>(h);
#ifdef FFNN_HAVE_NCNN
  if (r->backend == Backend::Ncnn) return ncnnOutputShapes(r->inner);
#endif
  #ifndef FF_MEDIATEK_ONLY
  return ffqnn::outputShapes(r->inner);
#else
  return {};
#endif
}

std::vector<std::string> outputNames(Handle h) {
  if (!h) return {};
  HandleRec* r = static_cast<HandleRec*>(h);
#ifdef FFNN_HAVE_NCNN
  if (r->backend == Backend::Ncnn) return {};
#endif
  #ifndef FF_MEDIATEK_ONLY
  return ffqnn::outputNames(r->inner);
#else
  return {};
#endif
}

std::vector<std::string> inputNames(Handle h) {
  if (!h) return {};
  HandleRec* r = static_cast<HandleRec*>(h);
#ifdef FFNN_HAVE_NCNN
  if (r->backend == Backend::Ncnn) return ncnnInputNames(r->inner);
#endif
  #ifndef FF_MEDIATEK_ONLY
  return ffqnn::inputNames(r->inner);
#else
  return {};
#endif
}

std::vector<std::vector<int>> inputShapes(Handle h) {
  if (!h) return {};
  HandleRec* r = static_cast<HandleRec*>(h);
#ifdef FFNN_HAVE_NCNN
  if (r->backend == Backend::Ncnn) return ncnnInputShapes(r->inner);
#endif
  #ifndef FF_MEDIATEK_ONLY
  return ffqnn::inputShapes(r->inner);
#else
  return {};
#endif
}

const char* lastError() {
  switch (g_active) {
    #ifndef FF_MEDIATEK_ONLY
    case Backend::Qnn: return qnnLastError();
#else
    case Backend::Qnn: return "QNN disabled in MediaTek-only build";
#endif
#ifdef FFNN_HAVE_NCNN
    case Backend::Ncnn: return ncnnLastError();
#else
    case Backend::Ncnn: return "ncnn backend not built";
#endif
    case Backend::Auto: return "no backend started";
  }
  return "unknown backend";
}

// Settable BEFORE init, which is the order the app uses: the pin is read from preferences
// at launch and the runtime is chosen afterwards. The ncnn side holds it in a file-scope
// global that `ncnnInit` does not reset, so it survives the backend coming up.
void setGpuPolicy(GpuPolicy p) {
#ifdef FFNN_HAVE_NCNN
  ncnnSetGpuPolicy(p);
#else
  (void)p;
#endif
}

void setLowMemory(bool on) {
#ifdef FFNN_HAVE_NCNN
  ncnnSetLowMemory(on);
#else
  (void)on;
#endif
}

DeviceInfo deviceInfo(Backend b) {
  switch (b) {
    #ifndef FF_MEDIATEK_ONLY
    case Backend::Qnn: return qnnDeviceInfo();
#else
    case Backend::Qnn: { DeviceInfo d; d.backend = Backend::Qnn; d.name = "QNN disabled"; return d; }
#endif
#ifdef FFNN_HAVE_NCNN
    case Backend::Ncnn: return ncnnDeviceInfo();
#else
    case Backend::Ncnn: {
      DeviceInfo d;
      d.backend = Backend::Ncnn;
      d.name = "ncnn backend not built";
      return d;
    }
#endif
    case Backend::Auto: return DeviceInfo();
  }
  return DeviceInfo();
}

std::vector<std::string> variantChain(Backend b) {
  switch (b) {
    #ifndef FF_MEDIATEK_ONLY
    case Backend::Qnn: return qnnChain();
#else
    case Backend::Qnn: return {};
#endif
    case Backend::Auto: return {};
    // One set of ncnn files runs on every part, so the chain is a single entry. It is NOT
    // an architecture and callers must not read it as one.
    case Backend::Ncnn: return {"ncnn"};
  }
  return {};
}

bool variantPresent(const std::string& v) {
  switch (g_active) {
    #ifndef FF_MEDIATEK_ONLY
    case Backend::Qnn: return qnnVariantPresent(v);
#else
    case Backend::Qnn: return false;
#endif
#ifdef FFNN_HAVE_NCNN
    case Backend::Ncnn: return ncnnVariantPresent(v);
#else
    case Backend::Ncnn: return false;
#endif
    case Backend::Auto: return false;
  }
  return false;
}

void useVariant(const std::string& v) {
#ifndef FF_MEDIATEK_ONLY
  if (g_active == Backend::Qnn) qnnUseTier(v);
#else
  (void)v;
#endif
}

const std::string& variant() {
  static const std::string none;
  #ifndef FF_MEDIATEK_ONLY
  return g_active == Backend::Qnn ? qnnTier() : none;
#else
  return none;
#endif
}

}  // namespace ffnn
