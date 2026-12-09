// UI Utilities Module
// Handles UI-related functions: status messages, loading indicators, formatting, etc.

const UIUtils = {
    dom: {},

    /**
     * Cache DOM references for UI elements
     */
    cacheDom(domRefs) {
        this.dom = domRefs;
    },

    /**
     * Show a status message
     * @param {string} message - Message text
     * @param {string} type - Message type: 'info', 'success', 'error'
     */
    showStatus(message, type = 'info') {
        const el = this.dom.statusMessage;
        if (!el) return;
        
        el.textContent = message;
        el.className = `status-message ${type}`;
        el.style.display = 'block';
        setTimeout(() => el.style.display = 'none', 5000);
    },

    /**
     * Show loading indicator
     * @param {string} message - Loading message
     */
    showLoading(message = 'Loading...') {
        if (!this.dom.imageContainer) return;
        
        this.dom.imageContainer.innerHTML = `
            <div class="loading">
                <div class="spinner"></div>
                <p>${message}</p>
            </div>
        `;
    },

    /**
     * Format step name from snake_case to Title Case
     * @param {string} step - Step name in snake_case
     * @returns {string} - Formatted step name
     */
    formatStepName(step) {
        return step
            .split('_')
            .map(word => word.charAt(0).toUpperCase() + word.slice(1))
            .join(' ');
    },

    /**
     * Render the step indicator
     * @param {Array} processingSteps - Array of step names
     */
    renderStepIndicator(processingSteps) {
        if (!this.dom.stepIndicator) return;
        
        this.dom.stepIndicator.innerHTML = processingSteps.map((step, i) => `
            <div class="step-item" data-index="${i}">
                <div class="step-circle">${i + 1}</div>
                <div class="step-label">${this.formatStepName(step)}</div>
            </div>
        `).join('');
    },

    /**
     * Update step indicator visual state
     * @param {number} currentStepIndex - Current step index
     * @param {Array} processingSteps - Array of step names
     * @param {Object} frameStatus - Frame status object with processing info
     */
    updateStepIndicator(currentStepIndex, processingSteps, frameStatus) {
        document.querySelectorAll('.step-item').forEach((item, i) => {
            const circle = item.querySelector('.step-circle');
            const stepName = processingSteps[i];
            const isCompleted = frameStatus.processing?.[stepName] === true;

            item.className = 'step-item';
            circle.className = 'step-circle';

            if (isCompleted) {
                item.classList.add('completed');
                circle.classList.add('completed');
            } else {
                item.classList.add('incomplete');
                circle.classList.add('incomplete');
            }

            if (i === currentStepIndex) {
                item.classList.add('active');
                circle.classList.add('active');
            }
        });
    },

    /**
     * Get action buttons configuration for a given step
     * @param {string} stepKey - Current step key
     * @param {Object} state - Application state
     * @returns {Array} - Array of action button configurations
     */
    getStepActions(stepKey, state) {
        const actionConfigs = {
            cropping: () => {
                if (state.cropper) {
                    return [
                        { label: 'Cancel Crop', action: 'cancelCrop', className: 'danger' },
                        { label: 'Apply Crop', action: 'applyCrop' }
                    ];
                }
                
                const actions = [
                    { label: 'Crop', action: 'startCrop', className: 'secondary' },
                    { label: 'Keep Original', action: 'keepOriginal' }
                ];
                
                if (state.hasProcessedImages) {
                    actions.push({ label: 'Revert', action: 'revertToOriginal', className: 'danger' });
                }
                
                return actions;
            },
            
            lane_checking: () => [
                { label: 'Clear All Points', action: 'clearAllPoints' },
                { label: 'Apply Lane Masks', action: 'applyLaneMasks' },
                { label: 'Skip', action: 'skipStep' }
            ],
            
            drivability_checking: () => [
                { label: 'Clear All Edits', action: 'clearDrivabilityEdits' },
                { label: 'Apply Drivability', action: 'applyDrivabilityEdits' },
                { label: 'Skip', action: 'skipStep' }
            ]
        };

        const config = actionConfigs[stepKey];
        return config ? (typeof config === 'function' ? config() : config) : [];
    },

    /**
     * Render action buttons
     * @param {string} stepKey - Current step key
     * @param {Object} state - Application state
     * @param {boolean} showDeleteButton - Whether to show delete frame button
     */
    renderActionButtons(stepKey, state, showDeleteButton = false) {
        if (!this.dom.stepActions) return;
        
        let actions = this.getStepActions(stepKey, state);

        if (showDeleteButton) {
            actions.push({ label: 'Delete Frame', action: 'deleteFrame', className: 'danger' });
        }

        this.dom.stepActions.innerHTML = actions.map(action => `
            <button data-action="${action.action}" class="${action.className || ''}">
                ${action.label}
            </button>
        `).join('');
    },

    /**
     * Update frame navigation button states
     * @param {HTMLSelectElement} frameSelect - Frame select element
     */
    updateFrameNavButtons(frameSelect) {
        if (!this.dom.prevFrameBtn || !this.dom.nextFrameBtn) return;
        
        this.dom.prevFrameBtn.disabled = frameSelect.selectedIndex <= 0;
        this.dom.nextFrameBtn.disabled = frameSelect.selectedIndex >= frameSelect.options.length - 1;
    }
};
