// Cropping Module
// Handles cropping functionality for frames

const CroppingModule = {
    state: null,
    dom: null,

    /**
     * Initialize the module with app state and DOM references
     */
    init(appState, domRefs) {
        this.state = appState;
        this.dom = domRefs;
    },

    /**
     * Load cropping view with RGB and lanes overlay
     * @param {string} frameId - Frame ID
     * @param {boolean} preferProcessed - Whether to prefer processed images
     */
    async loadCroppingView(frameId, preferProcessed) {
        const [rgbData, lanesData] = await Promise.all([
            ApiClient.getFrameImage(frameId, 'rgb_camera', preferProcessed),
            ApiClient.getFrameImage(frameId, 'parallel_lanes', false)
        ]);

        this.dom.imageContainer.innerHTML = `
            <div style="width: 100%; text-align: center;">
                <h3 style="color: #666; margin-bottom: 15px;">
                    Cropping - Adjust overlay opacity to see lanes
                </h3>
                <div style="position: relative; display: inline-block; max-width: 100%;">
                    <div style="position: absolute; top: 10px; right: 10px; z-index: 10; background: rgba(0,0,0,0.7); padding: 8px 12px; border-radius: 8px;">
                        <label style="color: white; font-size: 12px; margin-right: 8px;">Lane Overlay:</label>
                        <input type="range" id="croppingOpacitySlider" min="0" max="100" value="50" style="vertical-align: middle;">
                        <span id="croppingOpacityValue" style="color: white; margin-left: 8px; font-size: 12px;">50%</span>
                    </div>
                    <div style="position: relative; display: inline-block;">
                        <img id="currentImage" src="data:image/png;base64,${rgbData.data}" style="display: block; max-width: 100%; height: auto;">
                        <img id="croppingLanesImage" src="data:image/png;base64,${lanesData.data}" style="position: absolute; top: 0; left: 0; width: 100%; height: 100%; opacity: 0.5; pointer-events: none;">
                    </div>
                </div>
            </div>
        `;

        this.setupCroppingOpacityControl();
    },

    /**
     * Setup opacity control for cropping overlay
     */
    setupCroppingOpacityControl() {
        const opacitySlider = document.getElementById('croppingOpacitySlider');
        const opacityValue = document.getElementById('croppingOpacityValue');
        const lanesImage = document.getElementById('croppingLanesImage');

        if (opacitySlider && opacityValue && lanesImage) {
            lanesImage.style.opacity = opacitySlider.value / 100;
            opacitySlider.addEventListener('input', (e) => {
                lanesImage.style.opacity = e.target.value / 100;
                opacityValue.textContent = e.target.value + '%';
            });
        }
    },

    /**
     * Load standard view (no overlay)
     * @param {string} frameId - Frame ID
     * @param {boolean} preferProcessed - Whether to prefer processed images
     */
    async loadStandardView(frameId, preferProcessed) {
        const data = await ApiClient.getFrameImage(frameId, 'rgb_camera', preferProcessed);
        this.dom.imageContainer.innerHTML =
            `<img id="currentImage" src="data:image/png;base64,${data.data}">`;
    },

    /**
     * Start crop mode
     */
    startCrop() {
        if (this.state.cropper) {
            this.state.cropper.destroy();
        }

        const img = document.getElementById('currentImage');
        const aspectRatio = img.naturalWidth / img.naturalHeight;

        this.state.cropper = new Cropper(img, {
            viewMode: 1,
            dragMode: 'move',
            autoCropArea: 1.0,
            aspectRatio: aspectRatio,
            zoomable: false,
            scalable: false,
            rotatable: false
        });

        this.dom.imageContainer.classList.add('crop-mode');
        UIUtils.showStatus('Adjust crop area and click "Apply Crop"', 'info');
    },

    /**
     * Cancel crop mode
     */
    cancelCrop() {
        if (this.state.cropper) {
            this.state.cropper.destroy();
            this.state.cropper = null;
        }
        this.dom.imageContainer.classList.remove('crop-mode');
    },

    /**
     * Apply crop to current frame
     * @param {Function} onComplete - Callback after crop is applied
     */
    async applyCrop(onComplete) {
        if (!this.state.cropper) return;

        const cropData = this.state.cropper.getData();
        UIUtils.showStatus('Applying crop...', 'info');

        try {
            await ApiClient.request('/api/crop', {
                method: 'POST',
                body: { frame_id: this.state.currentFrame, crop: cropData }
            });

            UIUtils.showStatus('Crop applied!', 'success');
            this.cancelCrop();
            this.state.hasProcessedImages = true;
            
            if (onComplete) onComplete();
        } catch (error) {
            UIUtils.showStatus(`Error: ${error.message}`, 'error');
        }
    },

    /**
     * Keep original image without cropping
     * @param {Function} onComplete - Callback after saving
     */
    async keepOriginal(onComplete) {
        try {
            await ApiClient.request(`/api/frame/${this.state.currentFrame}/save-processed`, {
                method: 'POST'
            });

            this.state.hasProcessedImages = true;
            UIUtils.showStatus('Original kept', 'success');
            
            if (onComplete) onComplete();
        } catch (error) {
            UIUtils.showStatus(`Error: ${error.message}`, 'error');
        }
    },

    /**
     * Revert to original image
     * @param {Function} onReload - Callback to reload frame
     */
    async revertToOriginal(onReload) {
        if (!confirm('Revert to original? This will delete all processed images.')) return;

        try {
            await ApiClient.request(`/api/frame/${this.state.currentFrame}/revert`, {
                method: 'POST'
            });

            this.state.hasProcessedImages = false;
            UIUtils.showStatus('Reverted to original', 'success');
            
            if (onReload) onReload();
        } catch (error) {
            UIUtils.showStatus(`Error: ${error.message}`, 'error');
        }
    }
};
