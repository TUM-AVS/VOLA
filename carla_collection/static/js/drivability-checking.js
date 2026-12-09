// Drivability Checking Module
// Handles drivability editing and unlabeled instance management

const DrivabilityCheckingModule = {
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
     * Load drivability checking view
     * @param {string} frameId - Frame ID
     */
    async loadDrivabilityView(frameId) {
        const [rgbData, drivabilityData, points] = await Promise.all([
            ApiClient.getFrameImage(frameId, 'rgb_camera', true),
            ApiClient.getFrameImage(frameId, 'drivability', true),
            ApiClient.request(`/api/frame/${frameId}/drivability-points`)
        ]);

        this.state.drivabilityPoints = points || [];
        this.state.unlabeledInstances = [];

        // Disabled: Process auto-assigned instances (assuming all instances are labeled)
        // await this.processAutoAssignedInstances(
        //     (unlabeledData && unlabeledData.auto_assigned_instances) || []
        // );

        this.createDOM(rgbData, drivabilityData);
        this.cacheDrivabilityDom();
        this.bindEvents();
        this.renderUnlabeledInstances();

        this.localDom.drivabilityImage.onload = () => {
            this.setupInteractions();
            this.updateDisplay();
        };
    },

    /**
     * Process auto-assigned instances (small instances <= 20 pixels)
     * @param {Array} autoAssigned - Array of auto-assigned instances
     */
    async processAutoAssignedInstances(autoAssigned) {
        if (autoAssigned.length === 0) return;

        let addedCount = 0;
        for (const instance of autoAssigned) {
            const rep_x = instance.representative_point.x;
            const rep_y = instance.representative_point.y;

            // Check if a point at this location already exists (within 5 pixel radius)
            const exists = this.state.drivabilityPoints.some(p =>
                Math.abs(p.x - rep_x) < 5 && Math.abs(p.y - rep_y) < 5
            );

            if (!exists) {
                this.state.drivabilityPoints.push({
                    x: rep_x,
                    y: rep_y,
                    mask: instance.mask,
                    count: instance.count,
                    colorType: instance.assigned_color_type
                });
                addedCount++;
            }
        }

        if (addedCount > 0) {
            await this.savePoints();
            UIUtils.showStatus(`Auto-assigned ${addedCount} small instance(s) (≤20px)`, 'info');
        }
    },

    /**
     * Create DOM for drivability view
     * @param {Object} rgbData - RGB image data
     * @param {Object} drivabilityData - Drivability image data
     */
    createDOM(rgbData, drivabilityData) {
        this.dom.imageContainer.innerHTML = `
            <div style="display: flex; gap: 20px; width: 100%;">
                <div style="flex: 1;">
                    <h3 style="text-align: center; color: #666; margin-bottom: 15px;">
                        Drivability Editing - Scroll to zoom, Left-click to paint, Right-click to pan, Space to reset
                    </h3>
                    <div class="overlay-image-container" id="drivabilityOverlayContainer">
                        <div class="opacity-control">
                            <label>Drivability:</label>
                            <input type="range" id="drivabilityOpacity" min="0" max="100" value="60">
                            <span id="drivabilityOpacityValue" style="color: white;">60%</span>
                        </div>
                        <div class="image-stack">
                            <img id="drivabilityRgbImage" class="base-image" src="data:image/png;base64,${rgbData.data}">
                            <img id="drivabilityImage" class="overlay-image" src="data:image/png;base64,${drivabilityData.data}">
                            <canvas id="drivabilityPointsOverlay" class="lane-points-overlay"></canvas>
                        </div>
                    </div>
                </div>
                <div class="points-sidebar">
                    <div id="unlabeledInstancesSection"></div>
                    <h4>Drivability Points (${this.state.drivabilityPoints.length})</h4>
                    <div id="drivabilityPointsList"></div>
                </div>
            </div>
        `;
    },

    /**
     * Cache drivability-specific DOM elements
     */
    cacheDrivabilityDom() {
        this.localDom = {
            overlayContainer: document.getElementById('drivabilityOverlayContainer'),
            drivabilityImage: document.getElementById('drivabilityImage'),
            rgbImage: document.getElementById('drivabilityRgbImage'),
            pointsOverlay: document.getElementById('drivabilityPointsOverlay'),
            opacitySlider: document.getElementById('drivabilityOpacity'),
            opacityValue: document.getElementById('drivabilityOpacityValue'),
            pointsList: document.getElementById('drivabilityPointsList'),
            unlabeledSection: document.getElementById('unlabeledInstancesSection')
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
            overlayImage: this.localDom.drivabilityImage,
            overlayContainer: this.localDom.overlayContainer,
            baseImage: this.localDom.rgbImage,
            onOverlayClick: (x, y) => this.selectRegion(x, y),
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
            [this.localDom.rgbImage, this.localDom.drivabilityImage],
            this.zoomState
        );
        this.updateDisplay();
    },

    /**
     * Select a drivability region at coordinates
     * @param {number} x - X coordinate
     * @param {number} y - Y coordinate
     */
    async selectRegion(x, y) {
        try {
            // Clear any highlight
            this.state.highlightMask = null;
            this.localDom.unlabeledSection.querySelectorAll('.unlabeled-instance-item').forEach(item => {
                item.classList.remove('highlighted');
            });

            const result = await ApiClient.request(`/api/frame/${this.state.currentFrame}/drivability-instance-mask`, {
                method: 'POST',
                body: { x, y }
            });

            const colorTypeIndex = OverlayUtils.findClosestColorType(result.original_color, this.state.drivabilityColorTypes);
            this.state.drivabilityPoints.push({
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
        if (!this.localDom.drivabilityImage.naturalWidth) return;

        await OverlayUtils.updateOverlayDisplay({
            canvas: this.localDom.pointsOverlay,
            overlayImage: this.localDom.drivabilityImage,
            points: this.state.drivabilityPoints,
            colorTypes: this.state.drivabilityColorTypes,
            pointColors: this.state.pointColors,
            highlightMask: this.state.highlightMask,
            onComplete: () => this.renderPointsList()
        });
    },

    /**
     * Render points list in sidebar
     */
    renderPointsList() {
        const listDiv = this.localDom.pointsList;
        document.querySelector('.points-sidebar h4').textContent =
            `Drivability Points (${this.state.drivabilityPoints.length})`;

        if (this.state.drivabilityPoints.length === 0) {
            listDiv.innerHTML = '<div style="color: #999; font-size: 11px; text-align: center; padding: 20px;">Click to select regions</div>';
            return;
        }

        listDiv.innerHTML = OverlayUtils.renderPointsList({
            points: this.state.drivabilityPoints,
            pointColors: this.state.pointColors,
            colorTypes: this.state.drivabilityColorTypes,
            listType: 'drivability',
            emojis: null
        });

        OverlayUtils.setupColorIndicators(listDiv, 'drivability-color-select');
    },

    /**
     * Update point color type
     * @param {number} index - Point index
     * @param {number} colorTypeIndex - New color type index
     */
    async updatePointColor(index, colorTypeIndex) {
        this.state.drivabilityPoints[index].colorType = parseInt(colorTypeIndex, 10);
        await this.savePoints();
        await this.updateDisplay();
        UIUtils.showStatus('Drivability color updated', 'info');
    },

    /**
     * Remove a point
     * @param {number} index - Point index
     */
    async removePoint(index) {
        this.state.highlightMask = null;
        this.state.drivabilityPoints.splice(index, 1);
        await this.savePoints();
        await this.updateDisplay();
        UIUtils.showStatus('Point removed', 'info');
    },

    /**
     * Clear all drivability edits
     */
    async clearEdits() {
        if (!confirm('Clear all drivability edits?')) return;
        this.state.highlightMask = null;
        this.state.drivabilityPoints = [];
        await this.savePoints();
        await this.updateDisplay();
        UIUtils.showStatus('Drivability edits cleared', 'info');
    },

    /**
     * Save points to backend
     */
    async savePoints() {
        await ApiClient.request(`/api/frame/${this.state.currentFrame}/drivability-points`, {
            method: 'POST',
            body: { points: this.state.drivabilityPoints }
        });
    },

    /**
     * Apply drivability edits
     * @param {Function} onComplete - Callback after completion
     */
    async applyEdits(onComplete) {
        if (this.state.drivabilityPoints.length === 0) {
            UIUtils.showStatus('No drivability edits to apply', 'error');
            return;
        }

        try {
            const masksWithColors = this.state.drivabilityPoints.map(point => ({
                mask: point.mask,
                color: this.state.drivabilityColorTypes[point.colorType || 0].color
            }));

            await ApiClient.request(`/api/frame/${this.state.currentFrame}/apply-drivability-edits`, {
                method: 'POST',
                body: { masksWithColors }
            });

            UIUtils.showStatus('Drivability updated!', 'success');
            if (onComplete) onComplete();
        } catch (error) {
            UIUtils.showStatus(`Error: ${error.message}`, 'error');
        }
    },

    // ========================================================================
    // Unlabeled Instances Management
    // ========================================================================

    /**
     * Render unlabeled instances section
     */
    renderUnlabeledInstances() {
        if (!this.localDom.unlabeledSection) return;

        if (this.state.unlabeledInstances.length === 0) {
            this.localDom.unlabeledSection.innerHTML = '';
            return;
        }

        // Initialize assignments with default values (first color type)
        this.state.unlabeledAssignments = {};
        this.state.unlabeledInstances.forEach((instance, idx) => {
            this.state.unlabeledAssignments[idx] = 0;
        });

        const instancesHTML = this.state.unlabeledInstances.map((instance, idx) => {
            const semanticName = this.state.semanticClassNames[instance.semantic_id] || `Class ${instance.semantic_id}`;
            return this.createUnlabeledInstanceHTML(instance, idx, semanticName);
        }).join('');

        this.localDom.unlabeledSection.innerHTML = `
            <div class="unlabeled-section">
                <h5>⚠️ Unlabeled Instances (${this.state.unlabeledInstances.length})</h5>
                <p>Click an instance to see it highlighted on the image</p>
                ${instancesHTML}
                <div class="unlabeled-actions">
                    <button class="secondary" onclick="DrivabilityCheckingModule.clearUnlabeledInstances()">Dismiss</button>
                    <button class="primary" onclick="DrivabilityCheckingModule.applyUnlabeledAssignments()">Apply All</button>
                </div>
            </div>
        `;

        this.bindUnlabeledInstanceEvents();
    },

    /**
     * Create HTML for a single unlabeled instance
     * @param {Object} instance - Instance object
     * @param {number} idx - Instance index
     * @param {string} semanticName - Semantic class name
     * @returns {string} - HTML string
     */
    createUnlabeledInstanceHTML(instance, idx, semanticName) {
        const colorOptions = this.state.drivabilityColorTypes.map((ct, ctIdx) => `
            <option value="${ctIdx}" ${ctIdx === 0 ? 'selected' : ''}>
                ${ct.name}
            </option>
        `).join('');

        return `
            <div class="unlabeled-instance-item" data-instance-index="${idx}">
                <div class="instance-info">
                    <span class="instance-id">Instance #${instance.instance_id} <span style="color: #888; font-size: 11px;">(${semanticName})</span></span>
                    <span class="instance-pixels">${instance.count.toLocaleString()} px</span>
                </div>
                <div class="color-assignment">
                    <label>Color:</label>
                    <select data-instance-index="${idx}">
                        ${colorOptions}
                    </select>
                </div>
            </div>
        `;
    },

    /**
     * Bind event listeners for unlabeled instances
     */
    bindUnlabeledInstanceEvents() {
        // Add event listeners for select elements
        this.localDom.unlabeledSection.querySelectorAll('select').forEach(select => {
            select.addEventListener('change', (e) => {
                const idx = parseInt(e.target.dataset.instanceIndex);
                this.state.unlabeledAssignments[idx] = parseInt(e.target.value);
            });
        });

        // Add click listeners for highlighting
        this.localDom.unlabeledSection.querySelectorAll('.unlabeled-instance-item').forEach(item => {
            item.addEventListener('click', (e) => {
                // Don't trigger if clicking on the select
                if (e.target.tagName === 'SELECT' || e.target.tagName === 'OPTION') return;
                const idx = parseInt(item.dataset.instanceIndex);
                this.highlightInstance(idx);
            });
        });
    },

    /**
     * Highlight an unlabeled instance
     * @param {number} idx - Instance index
     */
    async highlightInstance(idx) {
        if (!this.state.unlabeledInstances[idx]) return;

        // Remove previous highlighting
        this.localDom.unlabeledSection.querySelectorAll('.unlabeled-instance-item').forEach(item => {
            item.classList.remove('highlighted');
        });

        // Highlight the clicked item
        const item = this.localDom.unlabeledSection.querySelector(`[data-instance-index="${idx}"]`);
        if (item) item.classList.add('highlighted');

        // Get the mask for this instance and overlay it
        const instance = this.state.unlabeledInstances[idx];
        const point = instance.representative_point;

        try {
            const result = await ApiClient.request(`/api/frame/${this.state.currentFrame}/drivability-instance-mask`, {
                method: 'POST',
                body: { x: point.x, y: point.y }
            });

            // Temporarily store the highlight mask
            this.state.highlightMask = result.mask;
            await this.updateDisplay();
        } catch (error) {
            console.error('Error highlighting instance:', error);
        }
    },

    /**
     * Clear/dismiss unlabeled instances
     */
    clearUnlabeledInstances() {
        this.state.unlabeledInstances = [];
        this.state.highlightMask = null;
        this.renderUnlabeledInstances();
        this.updateDisplay();
        UIUtils.showStatus('Dismissed unlabeled instances', 'info');
    },

    /**
     * Apply color assignments to all unlabeled instances
     */
    async applyUnlabeledAssignments() {
        if (this.state.unlabeledInstances.length === 0) return;

        try {
            // For each unlabeled instance, create a mask and add to drivability points
            for (let idx = 0; idx < this.state.unlabeledInstances.length; idx++) {
                const instance = this.state.unlabeledInstances[idx];
                const colorTypeIndex = this.state.unlabeledAssignments[idx];
                const point = instance.representative_point;

                // Get the mask for this instance
                const result = await ApiClient.request(`/api/frame/${this.state.currentFrame}/drivability-instance-mask`, {
                    method: 'POST',
                    body: { x: point.x, y: point.y }
                });

                // Add to drivability points
                this.state.drivabilityPoints.push({
                    x: result.x,
                    y: result.y,
                    mask: result.mask,
                    count: result.count,
                    colorType: colorTypeIndex
                });
            }

            await this.savePoints();

            // Clear unlabeled instances
            const count = this.state.unlabeledInstances.length;
            this.state.unlabeledInstances = [];
            this.state.highlightMask = null;
            this.renderUnlabeledInstances();

            await this.updateDisplay();
            UIUtils.showStatus(`Assigned colors to ${count} unlabeled instance(s)`, 'success');
        } catch (error) {
            UIUtils.showStatus(`Error: ${error.message}`, 'error');
        }
    }
};
