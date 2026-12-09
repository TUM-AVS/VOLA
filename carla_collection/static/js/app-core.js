// App Core Module
// Main application orchestration and state management

const App = {
    // Application state
    state: {
        currentFrame: null,
        currentStepIndex: 0,
        frameStatus: {},
        hasProcessedImages: false,
        processingSteps: [],
        cropper: null,
        lanePoints: [],
        zoomLevel: 1,
        isDragging: false,
        laneColorTypes: [
            { name: 'Current lane', color: [0, 255, 0] },
            { name: 'Changeable lanes', color: [0, 255, 255] },
            { name: 'Unreachable lanes', color: [0, 165, 255] },
            { name: 'All visible segments', color: [0, 0, 255] }
        ],
        drivabilityPoints: [],
        drivabilityColorTypes: [],
        unlabeledInstances: [],
        unlabeledAssignments: {},
        highlightMask: null,
        semanticClassNames: {
            0: 'Unlabeled',
            21: 'Dynamic',
            22: 'Other',
            23: 'Water',
            25: 'Ground',
            26: 'Bridge'
        },
        pointColors: [
            '#FF1744', '#F50057', '#D500F9', '#651FFF',
            '#2979FF', '#00B0FF', '#00E5FF', '#1DE9B6',
            '#00E676', '#76FF03', '#C6FF00', '#FFEA00',
            '#FFC400', '#FF9100', '#FF3D00', '#FF5722'
        ]
    },

    // DOM references
    dom: {},

    // ============================================================================
    // Initialization
    // ============================================================================

    /**
     * Initialize the application
     */
    init() {
        this.cacheDom();
        this.initializeModules();
        UIUtils.renderStepIndicator(this.state.processingSteps);
        this.bindEvents();
        this.loadTowns();
        this.updateStats();
    },

    /**
     * Cache DOM element references
     */
    cacheDom() {
        this.dom = {
            townSelect: document.getElementById('townSelect'),
            frameSelect: document.getElementById('frameSelect'),
            frameInput: document.getElementById('frameInput'),
            loadFrameBtn: document.getElementById('loadFrameBtn'),
            prevFrameBtn: document.getElementById('prevFrameBtn'),
            nextFrameBtn: document.getElementById('nextFrameBtn'),
            stepIndicator: document.getElementById('stepIndicator'),
            imageContainer: document.getElementById('imageContainer'),
            stepActions: document.getElementById('stepActions'),
            statusMessage: document.getElementById('statusMessage'),
            currentFrameDisplay: document.getElementById('currentFrameDisplay'),
            totalFrames: document.getElementById('totalFrames'),
            processedFrames: document.getElementById('processedFrames')
        };
    },

    /**
     * Initialize all modules
     */
    initializeModules() {
        UIUtils.cacheDom(this.dom);
        CroppingModule.init(this.state, this.dom);
        LaneCheckingModule.init(this.state, this.dom);
        DrivabilityCheckingModule.init(this.state, this.dom);
    },

    /**
     * Bind global event listeners
     */
    bindEvents() {
        // Town and frame selection
        this.dom.townSelect.addEventListener('change', (e) => {
            this.loadFramesForTown(e.target.value);
        });

        this.dom.frameSelect.addEventListener('change', () => {
            this.syncFrameInputWithSelection();
        });

        if (this.dom.frameInput) {
            this.dom.frameInput.addEventListener('keydown', (e) => {
                if (e.key !== 'Enter') return;
                e.preventDefault();
                e.stopPropagation();
                this.loadFrameFromInput();
            });
        }

        this.dom.loadFrameBtn.addEventListener('click', () => this.loadFrame());
        this.dom.prevFrameBtn.addEventListener('click', () => this.navigateFrame(-1));
        this.dom.nextFrameBtn.addEventListener('click', () => this.navigateFrame(1));

        // Step navigation
        this.dom.stepIndicator.addEventListener('click', (e) => {
            const stepItem = e.target.closest('.step-item');
            if (!stepItem) return;
            this.navigateToStep(parseInt(stepItem.dataset.index, 10));
        });

        // Action button delegation
        this.dom.stepActions.addEventListener('click', (e) => {
            const button = e.target.closest('button[data-action]');
            if (!button) return;
            const action = button.dataset.action;
            this.handleAction(action);
        });

        // Global keyboard shortcuts
        document.addEventListener('keydown', (e) => this.handleGlobalKeydown(e));
    },

    /**
     * Handle global keyboard shortcuts
     */
    handleGlobalKeydown(e) {
        if (e.key === 'Escape' && this.state.cropper) {
            this.cancelCrop();
        }

        if (e.key === 'Enter' && this.state.cropper) {
            this.applyCrop();
        }

        if (e.code === 'Space' && this.isOverlayViewActive() && e.target.tagName !== 'INPUT') {
            e.preventDefault();
            this.resetOverlayView();
        }
    },

    /**
     * Handle action button clicks
     */
    handleAction(action) {
        const actionMap = {
            // Cropping actions
            startCrop: () => this.startCrop(),
            cancelCrop: () => this.cancelCrop(),
            applyCrop: () => this.applyCrop(),
            keepOriginal: () => this.keepOriginal(),
            revertToOriginal: () => this.revertToOriginal(),
            
            // Lane checking actions
            clearAllPoints: () => LaneCheckingModule.clearAllPoints(),
            applyLaneMasks: () => this.applyLaneMasks(),
            
            // Drivability actions
            clearDrivabilityEdits: () => DrivabilityCheckingModule.clearEdits(),
            applyDrivabilityEdits: () => this.applyDrivabilityEdits(),
            
            // General actions
            skipStep: () => this.skipStep(),
            deleteFrame: () => this.deleteFrame()
        };

        const handler = actionMap[action];
        if (handler) {
            handler();
        } else {
            console.warn(`No handler for action: ${action}`);
        }
    },

    // ============================================================================
    // Data Loading
    // ============================================================================

    /**
     * Load available towns
     */
    async loadTowns() {
        try {
            const towns = await ApiClient.getTowns();
            this.dom.townSelect.innerHTML = towns.map(t => `<option value="${t}">${t}</option>`).join('');
            if (towns.length > 0) {
                await this.loadFramesForTown(towns[0]);
                await this.loadFirstUnfinishedFrame();
            }
        } catch (error) {
            UIUtils.showStatus('Error loading towns', 'error');
        }
    },

    /**
     * Load frames for a specific town
     */
    async loadFramesForTown(town) {
        try {
            const frames = await ApiClient.getFramesForTown(town);
            this.dom.frameSelect.innerHTML = frames.map(frameId => {
                const frameNum = frameId.split('_').pop();
                return `<option value="${frameId}">${frameNum}</option>`;
            }).join('');
            this.syncFrameInputWithSelection();
        } catch (error) {
            UIUtils.showStatus('Error loading frames', 'error');
        }
    },

    /**
     * Load the first unfinished frame
     */
    async loadFirstUnfinishedFrame() {
        try {
            const allFrames = await ApiClient.getAllFrames();
            const select = this.dom.frameSelect;

            for (let i = 0; i < select.options.length; i++) {
                const frameId = select.options[i].value;
                const frameData = allFrames.find(frame => frame.id === frameId);
                if (!frameData) continue;

                const processing = frameData.processing || {};
                const allComplete = this.state.processingSteps.every(step => processing[step] === true);
                if (!allComplete) {
                    select.selectedIndex = i;
                    await this.loadFrame();
                    return;
                }
            }

            if (select.options.length > 0) {
                select.selectedIndex = 0;
                await this.loadFrame();
            }
        } catch (error) {
            console.error('Error loading first unfinished frame:', error);
        }
    },

    /**
     * Update statistics display
     */
    async updateStats() {
        try {
            const frames = await ApiClient.getAllFrames();
            const processed = frames.filter(frame => {
                const processing = frame.processing || {};
                return this.state.processingSteps.every(step => processing[step] === true);
            }).length;

            this.dom.totalFrames.textContent = frames.length;
            this.dom.processedFrames.textContent = processed;
        } catch (error) {
            console.error('Error updating stats:', error);
        }
    },

    // ============================================================================
    // Frame Loading
    // ============================================================================

    /**
     * Sync frame input with current dropdown selection
     */
    syncFrameInputWithSelection() {
        if (!this.dom.frameInput) return;

        const selectedOption = this.dom.frameSelect.selectedOptions[0];
        this.dom.frameInput.value = selectedOption ? selectedOption.text : '';
    },

    /**
     * Resolve typed frame input to a frame id in the current town
     * @param {string} rawInput - User-provided frame input
     * @returns {string|null} - Matching frame id or null if not found
     */
    resolveFrameIdFromInput(rawInput) {
        const normalizedInput = String(rawInput || '').trim().replace(/\.png$/i, '');
        if (!normalizedInput) return null;

        const options = Array.from(this.dom.frameSelect.options);
        if (options.length === 0) return null;

        const exactValueMatch = options.find(option => option.value === normalizedInput);
        if (exactValueMatch) return exactValueMatch.value;

        const exactDisplayMatch = options.find(option => option.text === normalizedInput);
        if (exactDisplayMatch) return exactDisplayMatch.value;

        if (/^\d+$/.test(normalizedInput)) {
            const padded = normalizedInput.padStart(4, '0');
            const paddedDisplayMatch = options.find(option => option.text === padded);
            if (paddedDisplayMatch) return paddedDisplayMatch.value;

            const paddedSuffixMatch = options.find(option => option.value.endsWith(`_${padded}`));
            if (paddedSuffixMatch) return paddedSuffixMatch.value;
        }

        return null;
    },

    /**
     * Load frame from typed frame input
     */
    async loadFrameFromInput() {
        if (!this.dom.frameInput) {
            await this.loadFrame();
            return;
        }

        const typedValue = this.dom.frameInput.value.trim();
        if (!typedValue) {
            await this.loadFrame();
            return;
        }

        const resolvedFrameId = this.resolveFrameIdFromInput(typedValue);
        if (!resolvedFrameId) {
            UIUtils.showStatus(`Frame ${typedValue} not found in selected town`, 'error');
            return;
        }

        this.dom.frameSelect.value = resolvedFrameId;
        this.syncFrameInputWithSelection();
        this.state.currentStepIndex = 0;
        await this.loadFrame();
    },

    /**
     * Load a frame
     * @param {boolean} skipStatusReload - Skip reloading frame status
     */
    async loadFrame(skipStatusReload = false) {
        const frameId = this.dom.frameSelect.value;
        if (!frameId) {
            UIUtils.showStatus('Please select a frame', 'error');
            return;
        }

        this.state.currentFrame = frameId;
    this.syncFrameInputWithSelection();
        this.dom.currentFrameDisplay.textContent = frameId;
        UIUtils.showLoading();

        try {
            if (!skipStatusReload) {
                this.state.frameStatus = await ApiClient.getFrameStatus(frameId);
                this.autoSelectStep();
            }

            const { has_processed } = await ApiClient.hasProcessedImages(frameId);
            this.state.hasProcessedImages = has_processed;

            const stepKey = this.currentStepKey();
            
            if (stepKey === 'lane_checking') {
                await LaneCheckingModule.loadLaneCheckingView(frameId);
            } else if (stepKey === 'drivability_checking') {
                await DrivabilityCheckingModule.loadDrivabilityView(frameId);
            } else {
                await this.loadSingleImage(frameId);
            }

            this.renderActionButtons();
            UIUtils.showStatus(`Loaded ${frameId}`, 'success');
        } catch (error) {
            UIUtils.showStatus(`Error: ${error.message}`, 'error');
        }
    },

    /**
     * Load single image view (for cropping or other steps)
     */
    async loadSingleImage(frameId) {
        const preferProcessed = this.state.currentStepIndex >= 1;

        if (this.state.cropper) {
            this.state.cropper.destroy();
            this.state.cropper = null;
        }

        if (this.currentStepKey() === 'cropping') {
            await CroppingModule.loadCroppingView(frameId, preferProcessed);
        } else {
            await CroppingModule.loadStandardView(frameId, preferProcessed);
        }
    },

    /**
     * Auto-select the first incomplete step
     */
    autoSelectStep() {
        const processing = this.state.frameStatus.processing || {};
        for (let i = 0; i < this.state.processingSteps.length; i++) {
            if (!processing[this.state.processingSteps[i]]) {
                this.state.currentStepIndex = i;
                UIUtils.updateStepIndicator(this.state.currentStepIndex, this.state.processingSteps, this.state.frameStatus);
                return;
            }
        }
        this.state.currentStepIndex = 0;
        UIUtils.updateStepIndicator(this.state.currentStepIndex, this.state.processingSteps, this.state.frameStatus);
    },

    // ============================================================================
    // Helper Methods
    // ============================================================================

    /**
     * Get current step key
     */
    currentStepKey() {
        return this.state.processingSteps[this.state.currentStepIndex];
    },

    /**
     * Check if overlay view is active
     */
    isOverlayViewActive() {
        return LaneCheckingModule.localDom.overlayContainer || DrivabilityCheckingModule.localDom.overlayContainer;
    },

    /**
     * Reset overlay view
     */
    resetOverlayView() {
        if (LaneCheckingModule.localDom.overlayContainer) {
            LaneCheckingModule.resetView();
        } else if (DrivabilityCheckingModule.localDom.overlayContainer) {
            DrivabilityCheckingModule.resetView();
        }
    },

    /**
     * Render action buttons
     */
    renderActionButtons() {
        UIUtils.renderActionButtons(this.currentStepKey(), this.state, !!this.state.currentFrame);
        UIUtils.updateFrameNavButtons(this.dom.frameSelect);
    },

    // ============================================================================
    // Cropping Actions (delegate to module)
    // ============================================================================

    startCrop() {
        CroppingModule.startCrop();
        this.renderActionButtons();
    },

    cancelCrop() {
        CroppingModule.cancelCrop();
        this.renderActionButtons();
    },

    async applyCrop() {
        await CroppingModule.applyCrop(async () => {
            await this.completeStep('cropping');
            await this.loadFrame();
            await this.moveToNextStep();
        });
    },

    async keepOriginal() {
        await CroppingModule.keepOriginal(async () => {
            await this.completeStep('cropping');
            await this.moveToNextStep();
        });
    },

    async revertToOriginal() {
        await CroppingModule.revertToOriginal(() => this.loadFrame());
    },

    // ============================================================================
    // Lane Checking Actions
    // ============================================================================

    async applyLaneMasks() {
        await LaneCheckingModule.applyLaneMasks(async () => {
            await this.completeStep('lane_checking');
            await this.moveToNextStep();
        });
    },

    // ============================================================================
    // Drivability Actions
    // ============================================================================

    async applyDrivabilityEdits() {
        await DrivabilityCheckingModule.applyEdits(async () => {
            await this.completeStep('drivability_checking');
            await this.moveToNextStep();
        });
    },

    // ============================================================================
    // Step Management
    // ============================================================================

    /**
     * Mark a step as complete
     */
    async completeStep(step) {
        try {
            await ApiClient.updateFrameStatus(this.state.currentFrame, step, true);
            await this.updateStats();
            this.state.frameStatus = await ApiClient.getFrameStatus(this.state.currentFrame);
            UIUtils.updateStepIndicator(this.state.currentStepIndex, this.state.processingSteps, this.state.frameStatus);
        } catch (error) {
            console.error('Error completing step:', error);
        }
    },

    /**
     * Move to next step
     */
    async moveToNextStep() {
        this.state.currentStepIndex += 1;
        UIUtils.updateStepIndicator(this.state.currentStepIndex, this.state.processingSteps, this.state.frameStatus);
        this.renderActionButtons();

        if (this.state.currentStepIndex >= this.state.processingSteps.length) {
            this.state.currentStepIndex = 0;
            UIUtils.updateStepIndicator(this.state.currentStepIndex, this.state.processingSteps, this.state.frameStatus);
            UIUtils.showStatus('All steps completed! Moving to next frame...', 'success');
            this.renderActionButtons();
            setTimeout(() => this.navigateFrame(1), 1000);
        } else {
            setTimeout(() => this.loadFrame(true), 500);
        }
    },

    /**
     * Skip current step
     */
    async skipStep() {
        const step = this.currentStepKey();
        await this.completeStep(step);
        UIUtils.showStatus('Step skipped', 'info');
        await this.moveToNextStep();
    },

    /**
     * Navigate to specific step
     */
    navigateToStep(stepIndex) {
        if (stepIndex < 0 || stepIndex >= this.state.processingSteps.length) return;

        if (this.state.cropper) {
            this.state.cropper.destroy();
            this.state.cropper = null;
        }

        this.state.currentStepIndex = stepIndex;
        UIUtils.updateStepIndicator(this.state.currentStepIndex, this.state.processingSteps, this.state.frameStatus);

        if (this.state.currentFrame) {
            this.loadFrame(true);
        }
    },

    /**
     * Navigate to previous/next frame
     */
    navigateFrame(direction) {
        const select = this.dom.frameSelect;
        const newIndex = select.selectedIndex + direction;

        if (newIndex >= 0 && newIndex < select.options.length) {
            select.selectedIndex = newIndex;
            this.state.currentStepIndex = 0;
            this.loadFrame();
            UIUtils.showStatus(`Moved to ${direction > 0 ? 'next' : 'previous'} frame`, 'info');
        }
    },

    /**
     * Delete current frame
     */
    async deleteFrame() {
        if (!confirm(`Delete frame ${this.state.currentFrame}? This cannot be undone.`)) return;

        try {
            // Remember the current frame's index before deletion
            const currentIndex = this.dom.frameSelect.selectedIndex;
            
            await ApiClient.deleteFrame(this.state.currentFrame);
            UIUtils.showStatus('Frame deleted', 'success');
            await this.updateStats();

            const town = this.dom.townSelect.value;
            await this.loadFramesForTown(town);

            if (this.dom.frameSelect.options.length > 0) {
                // Jump to the next frame (same index, which is now the next frame)
                // If we deleted the last frame, go to the new last frame
                const newIndex = Math.min(currentIndex, this.dom.frameSelect.options.length - 1);
                this.dom.frameSelect.selectedIndex = newIndex;
                await this.loadFrame();
            } else {
                UIUtils.showLoading('No frames available');
            }
        } catch (error) {
            UIUtils.showStatus(`Error: ${error.message}`, 'error');
        }
    }
};

// Initialize app when DOM is ready
document.addEventListener('DOMContentLoaded', () => App.init());
