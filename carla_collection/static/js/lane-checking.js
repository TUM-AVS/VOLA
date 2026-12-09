// Lane Checking Module
// Handles lane selection and mask application

const LaneCheckingModule = {
    state: null,
    dom: null,
    localDom: {},

    /**
     * Initialize the module with app state and DOM references
     */
    init(appState, domRefs) {
        this.state = appState;
        this.dom = domRefs;
    },

    /**
     * Load lane checking view
     * @param {string} frameId - Frame ID
     */
    async loadLaneCheckingView(frameId) {
        const [rgbData, lanesData] = await Promise.all([
            ApiClient.getFrameImage(frameId, 'rgb_camera', true),
            ApiClient.getFrameImage(frameId, 'parallel_lanes', true)
        ]);

        this.state.lanePoints = await ApiClient.request(`/api/frame/${frameId}/lane-points`) || [];

        this.dom.imageContainer.innerHTML = `
            <div style="display: flex; gap: 20px; width: 100%;">
                <div style="flex: 1;">
                    <h3 style="text-align: center; color: #666; margin-bottom: 15px;">
                        Lane Selection - Scroll to zoom, Left-click to select, Right-click to pan, Space to reset
                    </h3>
                    <div class="overlay-image-container" id="overlayContainer">
                        <div class="opacity-control">
                            <label>Lane Overlay:</label>
                            <input type="range" id="opacitySlider" min="0" max="100" value="60">
                            <span id="opacityValue" style="color: white;">60%</span>
                        </div>
                        <div class="image-stack" id="imageStack">
                            <img id="rgbImage" class="base-image" src="data:image/png;base64,${rgbData.data}">
                            <img id="lanesImage" class="overlay-image" src="data:image/png;base64,${lanesData.data}">
                            <canvas id="lanePointsOverlay" class="lane-points-overlay"></canvas>
                        </div>
                    </div>
                </div>
                <div class="points-sidebar">
                    <h4>Selected Lanes (${this.state.lanePoints.length})</h4>
                    <div id="pointsList"></div>
                </div>
            </div>
        `;

        this.cacheLaneDom();
        this.bindEvents();

        this.localDom.lanesImage.onload = () => {
            this.setupInteractions();
            this.updateDisplay();
        };
    },

    /**
     * Cache lane-specific DOM elements
     */
    cacheLaneDom() {
        this.localDom = {
            overlayContainer: document.getElementById('overlayContainer'),
            lanesImage: document.getElementById('lanesImage'),
            rgbImage: document.getElementById('rgbImage'),
            pointsOverlay: document.getElementById('lanePointsOverlay'),
            opacitySlider: document.getElementById('opacitySlider'),
            opacityValue: document.getElementById('opacityValue'),
            pointsList: document.getElementById('pointsList')
        };
    },

    /**
     * Bind event listeners
     */
    bindEvents() {
        this.localDom.pointsList.addEventListener('change', (e) => {
            const select = e.target.closest('select[data-index]');
            if (!select) return;
            this.updatePointColor(parseInt(select.dataset.index, 10), select.value);
        });

        this.localDom.pointsList.addEventListener('click', (e) => {
            const button = e.target.closest('button[data-index]');
            if (!button) return;
            this.removePoint(parseInt(button.dataset.index, 10));
        });
    },

    /**
     * Setup overlay interactions
     */
    setupInteractions() {
        const zoomState = {
            level: 1,
            isDragging: false,
            startX: 0,
            startY: 0,
            scrollLeft: 0,
            scrollTop: 0
        };

        OverlayUtils.setupOverlayInteractions({
            opacitySlider: this.localDom.opacitySlider,
            opacityValue: this.localDom.opacityValue,
            overlayImage: this.localDom.lanesImage,
            overlayContainer: this.localDom.overlayContainer,
            baseImage: this.localDom.rgbImage,
            onOverlayClick: (x, y) => this.selectLane(x, y),
            onDisplayUpdate: () => this.updateDisplay(),
            zoomState: zoomState
        });

        // Store zoom state for reset functionality
        this.zoomState = zoomState;
    },

    /**
     * Reset view to default zoom/position
     */
    resetView() {
        if (!this.localDom.overlayContainer) return;
        OverlayUtils.resetOverlayView(
            this.localDom.overlayContainer,
            [this.localDom.rgbImage, this.localDom.lanesImage],
            this.zoomState
        );
        this.updateDisplay();
    },

    /**
     * Select a lane at coordinates
     * @param {number} x - X coordinate
     * @param {number} y - Y coordinate
     */
    async selectLane(x, y) {
        try {
            const result = await ApiClient.request(`/api/frame/${this.state.currentFrame}/flood-fill`, {
                method: 'POST',
                body: { x, y }
            });

            const colorTypeIndex = OverlayUtils.findClosestColorType(result.original_color, this.state.laneColorTypes);
            this.state.lanePoints.push({
                x: result.x,
                y: result.y,
                mask: result.mask,
                count: result.count,
                colorType: colorTypeIndex
            });

            await this.savePoints();
            await this.updateDisplay();
            UIUtils.showStatus(`Added region with ${result.count} pixels`, 'success');
        } catch (error) {
            UIUtils.showStatus(`Error: ${error.message}`, 'error');
        }
    },

    /**
     * Update display (canvas and list)
     */
    async updateDisplay() {
        if (!this.localDom.lanesImage.naturalWidth) return;

        await OverlayUtils.updateOverlayDisplay({
            canvas: this.localDom.pointsOverlay,
            overlayImage: this.localDom.lanesImage,
            points: this.state.lanePoints,
            colorTypes: this.state.laneColorTypes,
            pointColors: this.state.pointColors,
            highlightMask: null,
            onComplete: () => this.renderPointsList()
        });
    },

    /**
     * Render points list in sidebar
     */
    renderPointsList() {
        const listDiv = this.localDom.pointsList;
        document.querySelector('.points-sidebar h4').textContent =
            `Selected Lanes (${this.state.lanePoints.length})`;

        if (this.state.lanePoints.length === 0) {
            listDiv.innerHTML = '<div style="color: #999; font-size: 11px; text-align: center; padding: 20px;">Click on lanes to select</div>';
            return;
        }

        const emojis = ['🟢', '🟡', '🟠', '🔴'];
        listDiv.innerHTML = OverlayUtils.renderPointsList({
            points: this.state.lanePoints,
            pointColors: this.state.pointColors,
            colorTypes: this.state.laneColorTypes,
            listType: 'lane',
            emojis: emojis
        });

        OverlayUtils.setupColorIndicators(listDiv, 'lane-color-select');
    },

    /**
     * Update point color type
     * @param {number} index - Point index
     * @param {number} colorTypeIndex - New color type index
     */
    async updatePointColor(index, colorTypeIndex) {
        this.state.lanePoints[index].colorType = parseInt(colorTypeIndex, 10);
        await this.savePoints();
        await this.updateDisplay();
        UIUtils.showStatus(`Updated to ${this.state.laneColorTypes[colorTypeIndex].name}`, 'info');
    },

    /**
     * Remove a point
     * @param {number} index - Point index
     */
    async removePoint(index) {
        this.state.lanePoints.splice(index, 1);
        await this.savePoints();
        await this.updateDisplay();
        UIUtils.showStatus('Point removed', 'info');
    },

    /**
     * Clear all points
     */
    async clearAllPoints() {
        if (!confirm('Clear all points?')) return;
        this.state.lanePoints = [];
        await this.savePoints();
        await this.updateDisplay();
        UIUtils.showStatus('All points cleared', 'info');
    },

    /**
     * Save points to backend
     */
    async savePoints() {
        await ApiClient.request(`/api/frame/${this.state.currentFrame}/lane-points`, {
            method: 'POST',
            body: { points: this.state.lanePoints }
        });
    },

    /**
     * Apply lane masks
     * @param {Function} onComplete - Callback after completion
     */
    async applyLaneMasks(onComplete) {
        if (this.state.lanePoints.length === 0) {
            UIUtils.showStatus('No points selected', 'error');
            return;
        }

        try {
            const masksWithColors = this.state.lanePoints.map(point => ({
                mask: point.mask,
                color: this.state.laneColorTypes[point.colorType || 0].color
            }));

            await ApiClient.request(`/api/frame/${this.state.currentFrame}/apply-lane-masks`, {
                method: 'POST',
                body: { masksWithColors }
            });

            UIUtils.showStatus('Lane masks applied!', 'success');
            if (onComplete) onComplete();
        } catch (error) {
            UIUtils.showStatus(`Error: ${error.message}`, 'error');
        }
    }
};
