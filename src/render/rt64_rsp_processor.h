//
// RT64
//

#pragma once

#include "hle/rt64_workload.h"

#include "rt64_descriptor_sets.h"

namespace RT64 {
    struct RSPProcessor {
        struct ProcessCB {
            uint32_t vertexStart;
            uint32_t vertexCount;
            float prevFrameWeight;
            float curFrameWeight;
        };

        struct ModifyCB {
            uint32_t modifyCount;
        };

        struct ProcessParams {
            RenderWorker *worker = nullptr;
            DrawData *drawData = nullptr;
            DrawBuffers *drawBuffers = nullptr;
            OutputBuffers *outputBuffers = nullptr;
            float prevFrameWeight = 0.0f;
            float curFrameWeight = 1.0f;
        };

        ProcessCB processCB;
        ModifyCB modifyCB;
        std::unique_ptr<RSPProcessDescriptorSet> processSet;
        std::unique_ptr<RSPModifyDescriptorSet> modifySet;
        const DrawBuffers *lastDrawBuffers = nullptr;
        // Cached R8_SINT view over the alternate srcNorm buffer (see bindSourceNormBuffer).
        std::unique_ptr<RenderBufferFormattedView> altNormView;
        const RenderBuffer *altNormBuffer = nullptr;

        RSPProcessor(RenderDevice *device);
        ~RSPProcessor();
        void process(const ProcessParams &p);
        // [wcw] Point srcNorm at an alternate (smoothed) buffer for this recording, or
        // restore the default draw-buffer normals when passed nullptr.
        void bindSourceNormBuffer(const RenderBuffer *buffer);
        void recordCommandList(RenderWorker *worker, const ShaderLibrary *shaderLibrary, const OutputBuffers *outputBuffers);
    };
};
