//
// RT64
//

#include "rt64_render_target.h"

#include <algorithm>
#include <chrono>
#include <mutex>

#include "gbi/rt64_f3d.h"
#include "shared/rt64_fb_common.h"
#include "shared/rt64_render_target_copy.h"
#include "shared/rt64_texture_copy.h"

#include "common/rt64_wcw_logic.h"

#include "rt64_raster_shader.h"

#define PRINT_CONSTRUCTOR_DESTRUCTOR 0

namespace RT64 {
    // RenderTarget
    
    const long RenderTarget::MaxDimension = 0x4000L;

    // [wcw fix] Deferred release of render target textures (aki-roadmap#4). Supersampling 2x hung the GPU (NVIDIA
    // Xid 13, DEVICE_HUNG) when a regrow destroyed the textures it replaced; keeping them alive avoided it with no
    // wait at all. Everything a target made from its textures goes with them and is destroyed first.
    struct WcwReleasedTextures {
        std::unique_ptr<RenderTexture> texture;
        std::unique_ptr<RenderTexture> resolvedTexture;
        std::unique_ptr<RenderTexture> downsampledTexture;
        std::unique_ptr<RenderTexture> dummyTexture;
        std::unique_ptr<RenderTextureView> textureView;
        std::unique_ptr<RenderTextureView> resolvedTextureView;
        std::unique_ptr<RenderFramebuffer> textureFramebuffer;
        std::unique_ptr<RenderFramebuffer> resolveFramebuffer;
        std::unique_ptr<RenderTargetCopyDescriptorSet> targetCopyDescSet;
        std::unique_ptr<TextureCopyDescriptorSet> textureCopyDescSet;
        std::unique_ptr<TextureCopyDescriptorSet> textureResolveDescSet;
        std::unique_ptr<BoxFilterDescriptorSet> filterDescSet;
        std::unique_ptr<FramebufferWriteDescriptorTextureSet> fbWriteDescSet;

        ~WcwReleasedTextures() {
            fbWriteDescSet.reset();
            filterDescSet.reset();
            textureResolveDescSet.reset();
            textureCopyDescSet.reset();
            targetCopyDescSet.reset();
            resolveFramebuffer.reset();
            textureFramebuffer.reset();
            resolvedTextureView.reset();
            textureView.reset();
            dummyTexture.reset();
            downsampledTexture.reset();
            resolvedTexture.reset();
            texture.reset();
        }
    };

    std::atomic<uint64_t> RenderTarget::wcwPresentsStarted = 0;
    std::atomic<uint64_t> RenderTarget::wcwPresentsFinished = 0;
    std::atomic<uint64_t> RenderTarget::wcwWorkloadsDone = 0;

    // Never destroyed statically: whatever is left at exit is destroyed by wcwCloseDeferred, before the device.
    static std::mutex wcwDeferredMutex;
    static WcwLogic::DeferredReleaseList<WcwReleasedTextures> &wcwDeferred = *new WcwLogic::DeferredReleaseList<WcwReleasedTextures>();
    static bool wcwDeferredClosed = false;
    static uint64_t wcwDeferredLoggedPeak = 0;

    static uint64_t wcwNowMs() {
        return uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    // Stamps released textures and keeps them until WcwLogic::releaseReady (after close they're destroyed at once).
    static void wcwDefer(std::unique_ptr<WcwReleasedTextures> released, uint64_t bytes) {
        std::scoped_lock<std::mutex> lock(wcwDeferredMutex);
        if (wcwDeferredClosed) {
            return;
        }

        WcwLogic::ReleaseStamp stamp;
        stamp.presentsStarted = RenderTarget::wcwPresentsStarted.load();
        stamp.workloadsDone = RenderTarget::wcwWorkloadsDone.load();
        stamp.ms = wcwNowMs();
        wcwDeferred.push(stamp, bytes, std::move(released));
        if (wcwDeferred.peakPendingBytes() >= (wcwDeferredLoggedPeak + (16ULL << 20))) {
            wcwDeferredLoggedPeak = wcwDeferred.peakPendingBytes();
            fprintf(stderr, "[wcw] render target deferred release: peak %.1f MB pending, %llu released\n", double(wcwDeferredLoggedPeak) / 1048576.0,
                (unsigned long long)(wcwDeferred.destroyedCount() + wcwDeferred.size()));
        }
    }

    bool RenderTarget::wcwDeferringRelease() {
        static const bool enabled = []() { const char *v = getenv("WCW_TARGET_DEFER"); return (v == nullptr) || (strcmp(v, "0") != 0); }();
        return enabled;
    }

    void RenderTarget::wcwNotePresentStart() {
        wcwPresentsStarted++;
    }

    void RenderTarget::wcwNotePresentEnd() {
        wcwPresentsFinished++;
    }

    void RenderTarget::wcwNoteWorkloadDone() {
        const uint64_t done = ++wcwWorkloadsDone;
        std::scoped_lock<std::mutex> lock(wcwDeferredMutex);
        wcwDeferred.collect(wcwPresentsFinished.load(), done, wcwNowMs());
    }

    void RenderTarget::wcwCloseDeferred() {
        std::scoped_lock<std::mutex> lock(wcwDeferredMutex);
        if (wcwDeferred.destroyedCount() > 0) {
            fprintf(stderr, "[wcw] render target deferred release: peak %.1f MB pending, %llu released\n", double(wcwDeferred.peakPendingBytes()) / 1048576.0,
                (unsigned long long)(wcwDeferred.destroyedCount() + wcwDeferred.size()));
        }

        wcwDeferred.clear();
        wcwDeferredClosed = true;
    }

    RenderTarget::RenderTarget(uint32_t addressForName, Framebuffer::Type type, const RenderMultisampling &multisampling, bool usesHDR) {
        this->addressForName = addressForName;
        this->type = type;
        this->multisampling = multisampling;
        this->usesHDR = usesHDR;

#if PRINT_CONSTRUCTOR_DESTRUCTOR
        fprintf(stdout, "RenderTarget(0x%p)\n", this);
#endif
    }

    RenderTarget::~RenderTarget() {
        // [wcw fix] Deferred too (settings applies destroy every target; aki-roadmap#4). With WCW_TARGET_DEFER=0 the
        // members go in reverse order, as before.
        if (wcwDeferringRelease()) {
            releaseTextures();
        }

#if PRINT_CONSTRUCTOR_DESTRUCTOR
        fprintf(stdout, "~RenderTarget(0x%p)\n", this);
#endif
    }

    void RenderTarget::releaseTextures() {
        // [wcw fix] Defer the textures' destruction (aki-roadmap#4). The stamp is taken after they left the target,
        // so a present that starts later can't pick them up.
        if (wcwDeferringRelease() && ((texture != nullptr) || (resolvedTexture != nullptr) || (dummyTexture != nullptr))) {
            std::unique_ptr<WcwReleasedTextures> released = std::make_unique<WcwReleasedTextures>();
            released->texture = std::move(texture);
            released->resolvedTexture = std::move(resolvedTexture);
            released->downsampledTexture = std::move(downsampledTexture);
            released->dummyTexture = std::move(dummyTexture);
            released->textureView = std::move(textureView);
            released->resolvedTextureView = std::move(resolvedTextureView);
            released->textureFramebuffer = std::move(textureFramebuffer);
            released->resolveFramebuffer = std::move(resolveFramebuffer);
            released->targetCopyDescSet = std::move(targetCopyDescSet);
            released->textureCopyDescSet = std::move(textureCopyDescSet);
            released->textureResolveDescSet = std::move(textureResolveDescSet);
            released->filterDescSet = std::move(filterDescSet);
            released->fbWriteDescSet = std::move(fbWriteDescSet);
            const uint64_t pixels = uint64_t(width) * height;
            const uint64_t samples = std::max<uint32_t>(multisampling.sampleCount, 1);
            const uint64_t formatBytes = (format != RenderFormat::UNKNOWN) ? RenderFormatSize(format) : 0;
            uint64_t bytes = 0;
            bytes += (released->texture != nullptr) ? (pixels * samples * formatBytes) : 0;
            bytes += (released->resolvedTexture != nullptr) ? (pixels * formatBytes) : 0;
            if ((released->downsampledTexture != nullptr) && (downsampledTextureMultiplier > 0)) {
                bytes += uint64_t(width / downsampledTextureMultiplier) * (height / downsampledTextureMultiplier) * formatBytes;
            }
            bytes += (released->dummyTexture != nullptr) ? (pixels * samples * RenderFormatSize(colorBufferFormat(usesHDR))) : 0;

            wcwDefer(std::move(released), bytes);
        }

        textureView.reset();
        resolvedTextureView.reset();
        texture.reset();
        resolvedTexture.reset();
        downsampledTexture.reset();
        dummyTexture.reset();
        textureFramebuffer.reset();
        resolveFramebuffer.reset();
        targetCopyDescSet.reset();
        textureCopyDescSet.reset();
        textureResolveDescSet.reset();
        filterDescSet.reset();
        fbWriteDescSet.reset();
    }

    bool RenderTarget::resize(RenderWorker *worker, uint32_t newWidth, uint32_t newHeight) {
        const bool insufficientSize = (width < newWidth) || (height < newHeight);
        if (insufficientSize) {
            // Pick the biggest width and height out of the current size and the new size.
            newWidth = std::max(width, newWidth);
            newHeight = std::max(height, newHeight);

            if (type == Framebuffer::Type::Depth) {
                setupDepth(worker, newWidth, newHeight);
            }
            else {
                setupColor(worker, newWidth, newHeight);
            }

            return true;
        }
        else {
            return false;
        }
    }

    void RenderTarget::setupColor(RenderWorker *worker, uint32_t width, uint32_t height) {
        assert(worker != nullptr);

        releaseTextures();

        this->width = width;
        this->height = height;

        downsampledTextureMultiplier = 0;
        format = colorBufferFormat(usesHDR);
        
        RenderClearValue clearValue = RenderClearValue::Color(RenderColor(), format);
        texture = worker->device->createTexture(RenderTextureDesc::ColorTarget(width, height, format, multisampling, &clearValue));
        textureView = texture->createTextureView(RenderTextureViewDesc::Texture2D(format));
        texture->setName("Render Target Color #" + std::to_string(addressForName));
        textureRevision++;

        if (multisampling.sampleCount > 1) {
            resolvedTexture = worker->device->createTexture(RenderTextureDesc::ColorTarget(width, height, format, RenderMultisampling(), &clearValue));
            resolvedTextureView = resolvedTexture->createTextureView(RenderTextureViewDesc::Texture2D(format));
            resolvedTexture->setName("Render Target Color Resolved #" + std::to_string(addressForName));
        }
    }

    void RenderTarget::setupDepth(RenderWorker *worker, uint32_t width, uint32_t height) {
        assert(worker != nullptr);

        releaseTextures();

        this->width = width;
        this->height = height;

        downsampledTextureMultiplier = 0;
        format = depthBufferFormat();
        
        RenderClearValue clearValue = RenderClearValue::Depth(RenderDepth(), RenderFormat::D32_FLOAT);
        texture = worker->device->createTexture(RenderTextureDesc::DepthTarget(width, height, format, multisampling, &clearValue));
        textureView = texture->createTextureView(RenderTextureViewDesc::Texture2D(format));
        texture->setName("Render Target Depth #" + std::to_string(addressForName));
        textureRevision++;
    }

    void RenderTarget::setupDummy(RenderWorker *worker) {
        assert(worker != nullptr);
        
        if (dummyTexture == nullptr) {
            dummyTexture = worker->device->createTexture(RenderTextureDesc::ColorTarget(width, height, colorBufferFormat(usesHDR), multisampling));
            dummyTexture->setName("Render Target Dummy");
        }
    }

    void RenderTarget::setupColorFramebuffer(RenderWorker *worker) {
        assert(worker != nullptr);

        if (textureFramebuffer == nullptr) {
            const RenderTexture *colorTexture = texture.get();
            textureFramebuffer = worker->device->createFramebuffer(RenderFramebufferDesc(&colorTexture, 1));
        }
    }

    void RenderTarget::setupResolveFramebuffer(RenderWorker *worker) {
        assert(worker != nullptr);
        assert(resolvedTexture != nullptr);

        if (resolveFramebuffer == nullptr) {
            const RenderTexture *colorTexture = resolvedTexture.get();
            resolveFramebuffer = worker->device->createFramebuffer(RenderFramebufferDesc(&colorTexture, 1));
        }
    }

    void RenderTarget::setupDepthFramebuffer(RenderWorker *worker) {
        assert(worker != nullptr);

        setupDummy(worker);

        if (textureFramebuffer == nullptr) {
            const RenderTexture *colorTexture = dummyTexture.get();
            textureFramebuffer = worker->device->createFramebuffer(RenderFramebufferDesc(&colorTexture, 1, texture.get()));
        }
    }
    
    void RenderTarget::copyFromTarget(RenderWorker *worker, RenderTarget *src, uint32_t x, uint32_t y, uint32_t width, uint32_t height, const ShaderLibrary *shaderLibrary) {
        assert(worker != nullptr);
        assert(src != nullptr);
        assert(format != src->format);

        // Select shader based on the formats.
        RenderTextureLayout requiredTextureLayout = RenderTextureLayout::UNKNOWN;
        const ShaderRecord *shaderRecord = nullptr;
        bool useDummyTexture = false;
        const bool srcUsesMSAA = (src->multisampling.sampleCount > 1);
        if ((format == colorBufferFormat(usesHDR)) && (src->format == depthBufferFormat())) {
            shaderRecord = srcUsesMSAA ? &shaderLibrary->rtCopyDepthToColorMS : &shaderLibrary->rtCopyDepthToColor;
            requiredTextureLayout = RenderTextureLayout::COLOR_WRITE;
            setupColorFramebuffer(worker);
        }
        else if ((format == depthBufferFormat()) && (src->format == colorBufferFormat(usesHDR))) {
            useDummyTexture = true;
            shaderRecord = srcUsesMSAA ? &shaderLibrary->rtCopyColorToDepthMS : &shaderLibrary->rtCopyColorToDepth;
            requiredTextureLayout = RenderTextureLayout::DEPTH_WRITE;
            setupDepthFramebuffer(worker);
        }
        else {
            assert(false && "Unsupported render target copy.");
        }

        if (src->targetCopyDescSet == nullptr) {
            src->targetCopyDescSet = std::make_unique<RenderTargetCopyDescriptorSet>(worker->device);
            src->targetCopyDescSet->setTexture(src->targetCopyDescSet->gInput, src->texture.get(), RenderTextureLayout::SHADER_READ, src->textureView.get());
        }

        thread_local std::vector<RenderTextureBarrier> framebufferBarriers;
        framebufferBarriers.clear();
        framebufferBarriers.emplace_back(RenderTextureBarrier(texture.get(), requiredTextureLayout));
        framebufferBarriers.emplace_back(RenderTextureBarrier(src->texture.get(), RenderTextureLayout::SHADER_READ));
        if (useDummyTexture) {
            framebufferBarriers.emplace_back(RenderTextureBarrier(dummyTexture.get(), RenderTextureLayout::COLOR_WRITE));
        }

        worker->commandList->barriers(RenderBarrierStage::GRAPHICS, framebufferBarriers);
        worker->commandList->setFramebuffer(textureFramebuffer.get());

        interop::RenderTargetCopyCB copyCB;
        copyCB.usesHDR = usesHDR;

        // Record the drawing command.
        RenderViewport targetViewport = RenderViewport(float(x), float(y), float(width), float(height));
        RenderRect targetRect(x, y, x + width, y + height);
        worker->commandList->setViewports(targetViewport);
        worker->commandList->setScissors(targetRect);
        worker->commandList->setPipeline(shaderRecord->pipeline.get());
        worker->commandList->setGraphicsPipelineLayout(shaderRecord->pipelineLayout.get());
        worker->commandList->setGraphicsDescriptorSet(src->targetCopyDescSet->get(), 0);
        worker->commandList->setGraphicsPushConstants(0, &copyCB);
        worker->commandList->setVertexBuffers(0, nullptr, 0, nullptr);
        worker->commandList->drawInstanced(3, 1, 0, 0);

        markForResolve();
    }

    void RenderTarget::resolveFromTarget(RenderWorker *worker, RenderTarget *src, const ShaderLibrary *shaderLibrary) {
        assert(!usesResolve() && "The target must not be an MSAA target to allow resolving from other targets.");

        const bool hwResolve = shaderLibrary->usesHardwareResolve && worker->device->getCapabilities().resolveRegion;
        RenderTextureBarrier resolveBarriers[] = {
            RenderTextureBarrier(src->texture.get(), hwResolve ? RenderTextureLayout::RESOLVE_SOURCE : RenderTextureLayout::SHADER_READ),
            RenderTextureBarrier(texture.get(), hwResolve ? RenderTextureLayout::RESOLVE_DEST : RenderTextureLayout::COLOR_WRITE)
        };
        
        const RenderRect srcRect(0, 0, std::min(width, src->width), std::min(height, src->height));
        worker->commandList->barriers(hwResolve ? RenderBarrierStage::COPY : RenderBarrierStage::GRAPHICS, resolveBarriers, uint32_t(std::size(resolveBarriers)));

        if (hwResolve) {
            worker->commandList->resolveTextureRegion(texture.get(), 0, 0, src->texture.get(), &srcRect);
        }
        else {
            if (src->textureResolveDescSet == nullptr) {
                src->textureResolveDescSet = std::make_unique<TextureCopyDescriptorSet>(worker->device);
                src->textureResolveDescSet->setTexture(src->textureResolveDescSet->gInput, src->texture.get(), RenderTextureLayout::SHADER_READ, src->textureView.get());
            }

            recordRasterResolve(worker, src->textureResolveDescSet.get(), srcRect.left, srcRect.top, srcRect.right - srcRect.left, srcRect.bottom - srcRect.top, shaderLibrary);
        }

        // Copy scaling attributes from source.
        resolutionScale = src->resolutionScale;
        downsampleMultiplier = src->downsampleMultiplier;
        misalignX = src->misalignX;
        invMisalignX = src->invMisalignX;
    }

    void RenderTarget::copyFromChanges(RenderWorker *worker, const FramebufferChange &fbChange, uint32_t fbWidth, uint32_t fbHeight, uint32_t rowStart, const ShaderLibrary *shaderLibrary) {
        assert(worker != nullptr);
        assert(fbChange.used);

        // Select shader based on the formats.
        RenderTextureLayout requiredTextureLayout = RenderTextureLayout::UNKNOWN;
        const ShaderRecord *shaderRecord = nullptr;
        bool useDummyTexture = false;
        if (format == colorBufferFormat(usesHDR)) {
            shaderRecord = &shaderLibrary->fbChangesDrawColor;
            requiredTextureLayout = RenderTextureLayout::COLOR_WRITE;
            setupColorFramebuffer(worker);
        }
        else if (format == depthBufferFormat()) {
            useDummyTexture = true;
            shaderRecord = &shaderLibrary->fbChangesDrawDepth;
            requiredTextureLayout = RenderTextureLayout::DEPTH_WRITE;
            setupDepthFramebuffer(worker);
        }
        else {
            assert(false && "Unsupported buffer format.");
        }

        thread_local std::vector<RenderTextureBarrier> framebufferBarriers;
        framebufferBarriers.clear();
        framebufferBarriers.emplace_back(RenderTextureBarrier(texture.get(), requiredTextureLayout));
        if (fbChange.pixelTexture != nullptr) { framebufferBarriers.emplace_back(RenderTextureBarrier(fbChange.pixelTexture.get(), RenderTextureLayout::SHADER_READ)); }
        if (fbChange.booleanTexture != nullptr) { framebufferBarriers.emplace_back(RenderTextureBarrier(fbChange.booleanTexture.get(), RenderTextureLayout::SHADER_READ)); }
        if (useDummyTexture) { framebufferBarriers.emplace_back(RenderTextureBarrier(dummyTexture.get(), RenderTextureLayout::COLOR_WRITE)); }

        worker->commandList->barriers(RenderBarrierStage::GRAPHICS, framebufferBarriers);
        worker->commandList->setFramebuffer(textureFramebuffer.get());

        struct FbChangesDrawCommonCB {
            uint32_t Resolution[2];
        };

        FbChangesDrawCommonCB commonCB;
        commonCB.Resolution[0] = fbWidth;
        commonCB.Resolution[1] = fbHeight;

        // Adjust the viewport and scissor to the center.
        // TODO: Should it query from the FB pair somehow if it's an FB pair that is supposed to have aspect ratio adjustment?
        float targetWidth, targetHeight, targetLeft, targetTop;
        const bool pillarBox = resolutionScale[0] > resolutionScale[1];
        if (pillarBox) {
            targetWidth = fbWidth * resolutionScale.y;
            targetHeight = fbHeight * resolutionScale.y;
            targetLeft = ((fbWidth * resolutionScale.x) / 2.0f) - (targetWidth / 2.0f);
            targetTop = rowStart * resolutionScale.y;
        }
        else {
            targetWidth = fbWidth * resolutionScale.x;
            targetHeight = fbHeight * resolutionScale.x;
            targetLeft = 0.0f;
            targetTop = rowStart * resolutionScale.y + ((fbHeight * resolutionScale.y) / 2.0f) - (targetHeight / 2.0f);
        }
        
        // Record the drawing command.
        long scissorLeft = long(floor(targetLeft));
        long scissorTop = long(floor(targetTop));
        long scissorRight = long(ceil(targetLeft + targetWidth));
        long scissorBottom = long(ceil(targetTop + targetHeight));
        RenderViewport targetViewport = RenderViewport(targetLeft, targetTop, targetWidth, targetHeight);
        RenderRect targetRect(static_cast<int32_t>(scissorLeft), static_cast<int32_t>(scissorTop), static_cast<int32_t>(scissorRight), static_cast<int32_t>(scissorBottom));
        worker->commandList->setViewports(targetViewport);
        worker->commandList->setScissors(targetRect);
        worker->commandList->setPipeline(shaderRecord->pipeline.get());
        worker->commandList->setGraphicsPipelineLayout(shaderRecord->pipelineLayout.get());
        worker->commandList->setGraphicsPushConstants(0, &commonCB);
        worker->commandList->setGraphicsDescriptorSet(fbChange.drawDescSet->get(), 0);
        worker->commandList->setVertexBuffers(0, nullptr, 0, nullptr);
        worker->commandList->drawInstanced(3, 1, 0, 0);

        markForResolve();
    }

    void RenderTarget::clearColorTarget(RenderWorker *worker) {
        assert(worker != nullptr);

        setupColorFramebuffer(worker);

        worker->commandList->barriers(RenderBarrierStage::GRAPHICS, RenderTextureBarrier(texture.get(), RenderTextureLayout::COLOR_WRITE));
        worker->commandList->setFramebuffer(textureFramebuffer.get());
        worker->commandList->clearColor();

        markForResolve();
    }

    void RenderTarget::clearDepthTarget(RenderWorker *worker) {
        assert(worker != nullptr);

        setupDepthFramebuffer(worker);
        
        RenderTextureBarrier clearBarriers[] = {
            RenderTextureBarrier(texture.get(), RenderTextureLayout::DEPTH_WRITE),
            RenderTextureBarrier(dummyTexture.get(), RenderTextureLayout::COLOR_WRITE)
        };

        worker->commandList->barriers(RenderBarrierStage::GRAPHICS, clearBarriers, uint32_t(std::size(clearBarriers)));
        worker->commandList->setFramebuffer(textureFramebuffer.get());
        worker->commandList->clearDepth();
        
        markForResolve();
    }

    void RenderTarget::downsampleTarget(RenderWorker *worker, const ShaderLibrary *shaderLibrary) {
        assert(worker != nullptr);

        resolveTarget(worker, shaderLibrary);

        struct BoxFilterCB {
            interop::int2 Resolution;
            interop::int2 ResolutionScale;
            interop::int2 Misalignment;
        };

        if (downsampledTextureMultiplier != downsampleMultiplier) {
            // [wcw fix] Deferred like the other released textures (aki-roadmap#4).
            if (wcwDeferringRelease() && (downsampledTexture != nullptr)) {
                std::unique_ptr<WcwReleasedTextures> released = std::make_unique<WcwReleasedTextures>();
                released->downsampledTexture = std::move(downsampledTexture);
                const uint64_t bytes = uint64_t(width / std::max(downsampledTextureMultiplier, 1U)) * (height / std::max(downsampledTextureMultiplier, 1U)) *
                    RenderFormatSize(colorBufferFormat(usesHDR));
                wcwDefer(std::move(released), bytes);
            }

            downsampledTexture.reset(nullptr);
            downsampledTextureMultiplier = 0;
        }

        uint32_t scaledWidth = std::max(width / downsampleMultiplier, 1U);
        uint32_t scaledHeight = std::max(height / downsampleMultiplier, 1U);
        if (downsampledTexture == nullptr) {
            downsampledTexture = worker->device->createTexture(RenderTextureDesc::Texture2D(scaledWidth, scaledHeight, 1, colorBufferFormat(usesHDR), RenderTextureFlag::STORAGE | RenderTextureFlag::UNORDERED_ACCESS));
            downsampledTexture->setName("Render Target Downsampled");
            downsampledTextureMultiplier = downsampleMultiplier;
        }

        if (filterDescSet == nullptr) {
            filterDescSet = std::make_unique<BoxFilterDescriptorSet>(worker->device);
        }

        filterDescSet->setTexture(filterDescSet->gInput, getResolvedTexture(), RenderTextureLayout::SHADER_READ);
        filterDescSet->setTexture(filterDescSet->gOutput, downsampledTexture.get(), RenderTextureLayout::GENERAL);

        BoxFilterCB boxFilterCB;
        boxFilterCB.Resolution[0] = width;
        boxFilterCB.Resolution[1] = height;
        boxFilterCB.ResolutionScale[0] = downsampleMultiplier;
        boxFilterCB.ResolutionScale[1] = downsampleMultiplier;
        boxFilterCB.Misalignment[0] = invMisalignX;
        boxFilterCB.Misalignment[1] = 0;
        
        RenderTextureBarrier filterBarriers[] = {
            RenderTextureBarrier(getResolvedTexture(), RenderTextureLayout::SHADER_READ),
            RenderTextureBarrier(downsampledTexture.get(), RenderTextureLayout::GENERAL)
        };

        // Execute the compute shader for downsampling the image.
        const uint32_t BlockSize = 8;
        const uint32_t dispatchX = (scaledWidth + BlockSize - 1) / BlockSize;
        const uint32_t dispatchY = (scaledHeight + BlockSize - 1) / BlockSize;
        worker->commandList->barriers(RenderBarrierStage::COMPUTE, filterBarriers, uint32_t(std::size(filterBarriers)));
        worker->commandList->setPipeline(shaderLibrary->boxFilter.pipeline.get());
        worker->commandList->setComputePipelineLayout(shaderLibrary->boxFilter.pipelineLayout.get());
        worker->commandList->setComputePushConstants(0, &boxFilterCB);
        worker->commandList->setComputeDescriptorSet(filterDescSet->get(), 0);
        worker->commandList->dispatch(dispatchX, dispatchY, 1);
    }

    void RenderTarget::resolveTarget(RenderWorker *worker, const ShaderLibrary *shaderLibrary) {
        if (!resolvedTextureDirty || !usesResolve()) {
            return;
        }

        const bool hwResolve = shaderLibrary->usesHardwareResolve;
        RenderTextureBarrier resolveBarriers[] = {
            RenderTextureBarrier(texture.get(), hwResolve ? RenderTextureLayout::RESOLVE_SOURCE : RenderTextureLayout::SHADER_READ),
            RenderTextureBarrier(resolvedTexture.get(), hwResolve ? RenderTextureLayout::RESOLVE_DEST : RenderTextureLayout::COLOR_WRITE)
        };

        worker->commandList->barriers(hwResolve ? RenderBarrierStage::COPY : RenderBarrierStage::GRAPHICS, resolveBarriers, uint32_t(std::size(resolveBarriers)));
        
        if (hwResolve) {
            worker->commandList->resolveTexture(resolvedTexture.get(), texture.get());
        }
        else {
            if (textureResolveDescSet == nullptr) {
                textureResolveDescSet = std::make_unique<TextureCopyDescriptorSet>(worker->device);
                textureResolveDescSet->setTexture(textureResolveDescSet->gInput, texture.get(), RenderTextureLayout::SHADER_READ, textureView.get());
            }

            recordRasterResolve(worker, textureResolveDescSet.get(), 0, 0, width, height, shaderLibrary);
        }

        resolvedTextureDirty = false;
    }

    void RenderTarget::recordRasterResolve(RenderWorker *worker, const TextureCopyDescriptorSet *srcDescriptorSet, uint32_t x, uint32_t y, uint32_t width, uint32_t height, const ShaderLibrary *shaderLibrary) {
        assert(format != depthBufferFormat() && "Rasterization path should not be used for depth targets.");

        if (resolvedTexture != nullptr) {
            setupResolveFramebuffer(worker);
            worker->commandList->setFramebuffer(resolveFramebuffer.get());
        }
        else {
            setupColorFramebuffer(worker);
            worker->commandList->setFramebuffer(textureFramebuffer.get());
        }

        interop::TextureCopyCB textureCopyCB;
        textureCopyCB.uvScroll.x = float(x);
        textureCopyCB.uvScroll.y = float(y);
        textureCopyCB.uvScale.x = float(width);
        textureCopyCB.uvScale.y = float(height);

        const ShaderRecord &textureResolve = shaderLibrary->textureResolve;
        worker->commandList->setPipeline(textureResolve.pipeline.get());
        worker->commandList->setGraphicsPipelineLayout(textureResolve.pipelineLayout.get());
        worker->commandList->setVertexBuffers(0, nullptr, 0, nullptr);
        worker->commandList->setViewports(RenderViewport(float(x), float(y), float(width), float(height)));
        worker->commandList->setScissors(RenderRect(x, y, x + width, y + height));
        worker->commandList->setGraphicsDescriptorSet(srcDescriptorSet->get(), 0);
        worker->commandList->setGraphicsPushConstants(0, &textureCopyCB);
        worker->commandList->drawInstanced(3, 1, 0, 0);
    }

    void RenderTarget::markForResolve() {
        resolvedTextureDirty = true;
    }

    bool RenderTarget::usesResolve() const {
        return resolvedTexture != nullptr;
    }

    RenderTexture *RenderTarget::getResolvedTexture() const {
        return usesResolve() ? resolvedTexture.get() : texture.get();
    }
    
    RenderTextureView *RenderTarget::getResolvedTextureView() const {
        return usesResolve() ? resolvedTextureView.get() : textureView.get();
    }

    bool RenderTarget::isEmpty() const {
        return texture == nullptr;
    }

    void RenderTarget::computeScaledSize(uint32_t nativeWidth, uint32_t nativeHeight, hlslpp::float2 resolutionScale, uint32_t &scaledWidth, uint32_t &scaledHeight, uint32_t &misalignmentX) {
        const long nativeColorWidthClamped = std::clamp(lround(nativeWidth * resolutionScale.y), 1L, RenderTarget::MaxDimension);
        const long expandedColorWidthClamped = std::clamp(lround(nativeWidth * resolutionScale.x), 1L, RenderTarget::MaxDimension);
        const long colorHeightClamped = std::clamp(lround(nativeHeight * resolutionScale.y), 1L, RenderTarget::MaxDimension);
        scaledWidth = uint32_t(expandedColorWidthClamped);
        scaledHeight = uint32_t(colorHeightClamped);

        const long expandedPixels = std::labs(long(scaledWidth) - nativeColorWidthClamped) / 2;
        const long nativeAlignment = std::max(lround(resolutionScale.y), 1L);
        misalignmentX = static_cast<uint32_t>((nativeAlignment - (expandedPixels % nativeAlignment)) % nativeAlignment);
    }

    hlslpp::float2 RenderTarget::computeFixedResolutionScale(uint32_t nativeWidth, hlslpp::float2 resolutionScale) {
        long expandedColorWidthClamped = std::clamp(lround(nativeWidth * resolutionScale.x), 1L, RenderTarget::MaxDimension);

        // Alter the resolution scale so it outputs an even resolution number.
        expandedColorWidthClamped += expandedColorWidthClamped & 0x1;
        resolutionScale.x = float(expandedColorWidthClamped) / float(nativeWidth);
        return resolutionScale;
    }

    RenderFormat RenderTarget::colorBufferFormat(bool usesHDR) {
        return usesHDR ? RenderFormat::R16G16B16A16_UNORM : RenderFormat::R8G8B8A8_UNORM;
    }

    RenderFormat RenderTarget::depthBufferFormat() {
        return RenderFormat::D32_FLOAT;
    }
};