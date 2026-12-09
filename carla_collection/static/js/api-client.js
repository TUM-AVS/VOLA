// API Client Module
// Handles all communication with the backend API

const ApiClient = {
    /**
     * Make an API request
     * @param {string} url - API endpoint URL
     * @param {Object} options - Fetch options (method, body, etc.)
     * @returns {Promise<Object>} - JSON response data
     */
    async request(url, options = {}) {
        const config = {
            headers: { 'Content-Type': 'application/json' },
            ...options
        };

        if (options.body) {
            config.body = JSON.stringify(options.body);
        }

        const response = await fetch(url, config);
        const data = await response.json();

        if (data.error) {
            throw new Error(data.error);
        }

        return data;
    },

    // Convenience methods for common API calls
    getTowns() {
        return this.request('/api/towns');
    },

    getFramesForTown(town) {
        return this.request(`/api/town/${town}/frames`);
    },

    getAllFrames() {
        return this.request('/api/frames');
    },

    getFrameStatus(frameId) {
        return this.request(`/api/frame/${frameId}/status`);
    },

    hasProcessedImages(frameId) {
        return this.request(`/api/frame/${frameId}/has-processed`);
    },

    getFrameImage(frameId, imageType, processed = false) {
        return this.request(`/api/frame/${frameId}/${imageType}?processed=${processed}`);
    },

    updateFrameStatus(frameId, step, completed) {
        return this.request(`/api/frame/${frameId}/status`, {
            method: 'POST',
            body: { step, completed }
        });
    },

    deleteFrame(frameId) {
        return this.request(`/api/frame/${frameId}/delete`, {
            method: 'POST'
        });
    }
};
