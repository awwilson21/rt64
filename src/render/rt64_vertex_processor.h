//
// RT64
//

#pragma once

#include "hle/rt64_workload.h"

#include "rt64_descriptor_sets.h"

namespace RT64 {
    struct VertexProcessor {
        struct WorldCB {
            uint32_t vertexStart;
            uint32_t vertexCount;
            float prevFrameWeight;
            float curFrameWeight;
        };

        struct ProcessParams {
            RenderWorker *worker = nullptr;
            DrawData *drawData = nullptr;
            DrawBuffers *drawBuffers = nullptr;
            OutputBuffers *outputBuffers = nullptr;
            float curFrameWeight = 1.0f;
            float prevFrameWeight = 0.0f;
        };

        WorldCB worldCB;
        std::unique_ptr<RSPWorldDescriptorSet> descriptorSet;
        const DrawBuffers *lastDrawBuffers = nullptr;
        // Cached R8_SINT view over the alternate srcNorm buffer (see bindSourceNormBuffer).
        std::unique_ptr<RenderBufferFormattedView> altNormView;
        const RenderBuffer *altNormBuffer = nullptr;

        VertexProcessor(RenderDevice *device);
        ~VertexProcessor();
        void process(const ProcessParams &p);
        // [wcw] Point srcNorm at an alternate (smoothed) buffer for this recording, or
        // restore the default draw-buffer normals when passed nullptr.
        void bindSourceNormBuffer(const RenderBuffer *buffer);
        void recordCommandList(RenderWorker *worker, const ShaderLibrary *shaderLibrary, const OutputBuffers *outputBuffers);
    };
};
