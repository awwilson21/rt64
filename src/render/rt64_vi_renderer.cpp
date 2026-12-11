//
// RT64
//

#include "rt64_vi_renderer.h"

#include "shared/rt64_hlsl.h"
#include "shared/rt64_video_interface.h"

#include "rt64_hdr_output.h"

namespace RT64 {
    // VIRenderer

    VIRenderer::VIRenderer() { }

    VIRenderer::~VIRenderer() { }

    inline hlslpp::float2 computeHDSize(hlslpp::float2 sdSize, hlslpp::float2 resolutionScale, uint32_t downsamplingScale) {
        return (sdSize * resolutionScale) / float(downsamplingScale);
    }

    inline hlslpp::float2 fromSDtoHD(hlslpp::float2 coordinate, hlslpp::float2 sdSize, hlslpp::float2 hdSize) {
        const hlslpp::float2 relativeScale = hdSize / sdSize;
        return coordinate * relativeScale;
    }

    inline hlslpp::float2 fromHDtoWindow(hlslpp::float2 coordinate, hlslpp::float2 hdSize, hlslpp::float2 windowSize) {
        const hlslpp::float2 hdCenter = hdSize / 2;
        const hlslpp::float2 windowCenter = windowSize / 2;
        const hlslpp::float2 relativeCoordinate = { coordinate.x - hdCenter.x, coordinate.y - hdCenter.y };

        // Window is wider than virtual HD TV, we do pillarboxing.
        float relativeScale;
        if ((windowSize.x / windowSize.y) > (hdSize.x / hdSize.y)) {
            relativeScale = windowSize.y / hdSize.y;
        }
        // Window is taller than virtual HD TV, we do letterboxing.
        else {
            relativeScale = windowSize.x / hdSize.x;
        }

        return windowCenter + relativeCoordinate * relativeScale;
    }

    void VIRenderer::render(const RenderParams &p) {
        const ShaderRecord *shader = nullptr;
        const RenderSampler *sampler = nullptr;
        const bool offscreen = (p.outputWidth > 0) && (p.outputHeight > 0);
        // [wcw hdr] Drawing into an scRGB swap chain (offscreen targets stay SDR).
        const bool hdr = !offscreen && HdrOutput::active();
        if (offscreen) {
            shader = &p.shaderLibrary->videoInterfaceBox;
            sampler = p.shaderLibrary->samplerLibrary.linear.borderBorder.get();
        }
        else switch (p.filtering) {
        case UserConfiguration::Filtering::Nearest:
            shader = hdr ? &p.shaderLibrary->videoInterfaceNearestHdr : &p.shaderLibrary->videoInterfaceNearest;
            sampler = p.shaderLibrary->samplerLibrary.nearest.borderBorder.get();
            break;
        case UserConfiguration::Filtering::AntiAliasedPixelScaling:
            shader = hdr ? &p.shaderLibrary->videoInterfacePixelHdr : &p.shaderLibrary->videoInterfacePixel;
            sampler = p.shaderLibrary->samplerLibrary.linear.borderBorder.get();
            break;
        case UserConfiguration::Filtering::Bicubic:
            shader = hdr ? &p.shaderLibrary->videoInterfaceBicubicHdr : &p.shaderLibrary->videoInterfaceBicubic;
            sampler = p.shaderLibrary->samplerLibrary.linear.borderBorder.get();
            break;
        case UserConfiguration::Filtering::Linear:
        default:
            shader = hdr ? &p.shaderLibrary->videoInterfaceLinearHdr : &p.shaderLibrary->videoInterfaceLinear;
            sampler = p.shaderLibrary->samplerLibrary.linear.borderBorder.get();
            break;
        }

        if ((descriptorSet == nullptr) || (descriptorSetSampler != sampler)) {
            descriptorSet = std::make_unique<VideoInterfaceDescriptorSet>(sampler, p.device);
            descriptorSetSampler = sampler;
        }

        descriptorSet->setTexture(descriptorSet->gInput, p.texture, RenderTextureLayout::SHADER_READ);

        RenderViewport viewport;
        RenderRect scissor;
        if (offscreen) {
            getViewportAndScissor(hlslpp::float2(float(p.outputWidth), float(p.outputHeight)), *p.vi, p.resolutionScale, p.downsamplingScale, p.removeBlackBorders, viewport, scissor);
        }
        else {
            getViewportAndScissor(p.swapChain, *p.vi, p.resolutionScale, p.downsamplingScale, p.removeBlackBorders, viewport, scissor);
        }
        p.commandList->setViewports(viewport);
        p.commandList->setScissors(scissor);

        interop::VideoInterfaceCB pushConstants;
        pushConstants.videoResolution = computeHDSize(hlslpp::float2(p.vi->fbSize()), p.resolutionScale, p.downsamplingScale);
        pushConstants.textureResolution = { float(p.textureWidth), float(p.textureHeight) };
        pushConstants.gamma = p.vi->gamma();
        pushConstants.hdrScale = hdr ? HdrOutput::sdrScale() : 0.0f;
        pushConstants.sharpen = p.sharpen;
        // [wcw] DIAGNOSTIC: the shader samples with a BORDER sampler (out of range = black).
        // Log the size math to catch a VI-vs-texture mismatch producing an all-border quad.
        { static int vr = 0; static const bool wcwTrace = getenv("WCW_TRACE") != nullptr; if (wcwTrace && (vr++ % 120) == 0) {
            hlslpp::uint2 fbsz = p.vi->fbSize();
            fprintf(stderr, "[wcw][viblit#%d] vi.fbSize=%ux%u videoRes=(%.0f,%.0f) texRes=(%.0f,%.0f) gamma=%d\n",
                vr, (unsigned)fbsz.x, (unsigned)fbsz.y,
                (float)pushConstants.videoResolution.x, (float)pushConstants.videoResolution.y,
                (float)pushConstants.textureResolution.x, (float)pushConstants.textureResolution.y,
                (int)pushConstants.gamma); } }

        p.commandList->setPipeline(shader->pipeline.get());
        p.commandList->setGraphicsPipelineLayout(shader->pipelineLayout.get());
        p.commandList->setGraphicsDescriptorSet(descriptorSet->get(), 0);
        p.commandList->setGraphicsPushConstants(0, &pushConstants);
        p.commandList->setVertexBuffers(0, nullptr, 0, nullptr);
        p.commandList->drawInstanced(3, 1, 0, 0);
    }

    void VIRenderer::getTVSize(const VI &vi, hlslpp::float2 resolutionScale, uint32_t downsamplingScale, bool removeBlackBorders, hlslpp::float2 &sdSize, hlslpp::float2 &hdSize) {
        // Same as getViewportAndScissor below.
        const hlslpp::float2 fbSizeF = hlslpp::float2(vi.fbSize());
        sdSize = removeBlackBorders ? hlslpp::float2(fbSizeF.y * (4.0f / 3.0f), fbSizeF.y) : hlslpp::float2(320.0f, 240.0f);
        hdSize = computeHDSize(sdSize, resolutionScale, downsamplingScale);
    }

    RenderViewport VIRenderer::getTVRect(hlslpp::float2 windowSize, hlslpp::float2 hdSize) {
        const hlslpp::float2 topLeft = fromHDtoWindow({ 0.0f, 0.0f }, hdSize, windowSize);
        const hlslpp::float2 bottomRight = fromHDtoWindow(hdSize, hdSize, windowSize);
        return RenderViewport(topLeft.x, topLeft.y, bottomRight.x - topLeft.x, bottomRight.y - topLeft.y);
    }

    void VIRenderer::getViewportAndScissor(const RenderSwapChain *swapChain, const VI &vi, hlslpp::float2 resolutionScale, uint32_t downsamplingScale, bool removeBlackBorders, RenderViewport &viewport, RenderRect &scissor) {
        getViewportAndScissor(hlslpp::float2(float(swapChain->getWidth()), float(swapChain->getHeight())), vi, resolutionScale, downsamplingScale, removeBlackBorders, viewport, scissor);
    }

    void VIRenderer::getViewportAndScissor(hlslpp::float2 windowSize, const VI &vi, hlslpp::float2 resolutionScale, uint32_t downsamplingScale, bool removeBlackBorders, RenderViewport &viewport, RenderRect &scissor) {
        // We define three different coordinate spaces to work with to translate the VI parameters into the Window.
        //
        // VideoSD: This corresponds to the SD TV Scanline space, which is what the VI natively works on.
        // 
        // VideoHD: This corresponds to what the imaginary "HD" TV would be if it supported the amount of scanlines
        // desired by the resolution scale (divided by the downsampling scale) and a wider aspect ratio.
        // 
        // Window: The native coordinate space of the device's render target.
        //
        // The provided buffer doesn't necessarily have the same dimensions that the VI will sample to display it 
        // on the screen. To work around that, the viewport the buffer will be drawn in will be expanded so only
        // the region of interest is rendered. A scissor will cut it off correctly according to the coordinates
        // specified by the VI.
        // [wcw fix] The virtual SD TV is always a 4:3 frame. Deriving its size from the
        // framebuffer's pixel dimensions gave a 2:1 "TV" for WCW's anamorphic 480x240
        // hi-res fb, stretching the present and defeating pillarboxing in Original mode.
        // Keep the fb's row count for scaling but force the 4:3 width.
        const hlslpp::float2 fbSizeF = hlslpp::float2(vi.fbSize());
        const hlslpp::float2 sdSize = removeBlackBorders ? hlslpp::float2(fbSizeF.y * (4.0f / 3.0f), fbSizeF.y) : hlslpp::float2(320.0f, 240.0f);
        const hlslpp::float2 hdSize = computeHDSize(sdSize, resolutionScale, downsamplingScale);

        // Query the VI for the current rendering area.
        hlslpp::float4 viViewRect = vi.viewRectangle() * sdSize.xyxy;
        hlslpp::float4 viCropRect = vi.cropRectangle() * sdSize.xyxy;

        // Scale all the rectangles to the space of the Window.
        hlslpp::float2 topLeftViewport = fromSDtoHD({ float(viViewRect.x), float(viViewRect.y) }, sdSize, hdSize);
        hlslpp::float2 bottomRightViewport = fromSDtoHD({ float(viViewRect.x + viViewRect.z), float(viViewRect.y + viViewRect.w) }, sdSize, hdSize);
        topLeftViewport = fromHDtoWindow(topLeftViewport, hdSize, windowSize);
        bottomRightViewport = fromHDtoWindow(bottomRightViewport, hdSize, windowSize);

        hlslpp::float2 topLeftScissor = fromSDtoHD({ float(viCropRect.x), float(viCropRect.y) }, sdSize, hdSize);
        hlslpp::float2 bottomRightScissor = fromSDtoHD({ float(viCropRect.x + viCropRect.z), float(viCropRect.y + viCropRect.w) }, sdSize, hdSize);
        topLeftScissor = fromHDtoWindow(topLeftScissor, hdSize, windowSize);
        bottomRightScissor = fromHDtoWindow(bottomRightScissor, hdSize, windowSize);

        viewport = RenderViewport(topLeftViewport.x, topLeftViewport.y, bottomRightViewport.x - topLeftViewport.x, bottomRightViewport.y - topLeftViewport.y);
        scissor = RenderRect(static_cast<int32_t>(lround(topLeftScissor.x)), static_cast<int32_t>(lround(topLeftScissor.y)), static_cast<int32_t>(lround(bottomRightScissor.x)), static_cast<int32_t>(lround(bottomRightScissor.y)));
    }
};