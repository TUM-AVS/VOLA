// Overlay Utilities Module
// Shared functions for overlay views (lane checking and drivability checking)
// Eliminates duplication between the two similar views

const OverlayUtils = {
    /**
     * Find the closest color type for a given BGR color
     * @param {Array} bgrColor - BGR color array [B, G, R]
     * @param {Array} colorTypes - Array of color type objects with {name, color}
     * @returns {number} - Index of the closest color type
     */
    findClosestColorType(bgrColor, colorTypes) {
        let minDist = Infinity;
        let bestMatch = 0;

        colorTypes.forEach((ct, idx) => {
            const dist = Math.sqrt(
                Math.pow(bgrColor[0] - ct.color[0], 2) +
                Math.pow(bgrColor[1] - ct.color[1], 2) +
                Math.pow(bgrColor[2] - ct.color[2], 2)
            );
            if (dist < minDist) {
                minDist = dist;
                bestMatch = idx;
            }
        });

        return bestMatch;
    },

    /**
     * Decode a base64 mask image to ImageData
     * @param {string} mask - Base64 encoded mask
     * @param {number} width - Canvas width
     * @param {number} height - Canvas height
     * @returns {Promise<ImageData>} - Decoded image data
     */
    decodeMask(mask, width, height) {
        return new Promise((resolve) => {
            const maskImg = new Image();
            maskImg.onload = () => {
                const tempCanvas = document.createElement('canvas');
                tempCanvas.width = width;
                tempCanvas.height = height;
                const tempCtx = tempCanvas.getContext('2d');
                tempCtx.drawImage(maskImg, 0, 0);
                resolve(tempCtx.getImageData(0, 0, width, height));
            };
            maskImg.src = 'data:image/png;base64,' + mask;
        });
    },

    /**
     * Draw colored masks on canvas
     * @param {CanvasRenderingContext2D} ctx - Canvas context
     * @param {Array} points - Array of point objects with {mask, colorType}
     * @param {Array} colorTypes - Array of color type objects
     * @param {number} width - Canvas width
     * @param {number} height - Canvas height
     * @param {string|null} highlightMask - Optional highlight mask for special highlighting
     */
    async drawMasksOnCanvas(ctx, points, colorTypes, width, height, highlightMask = null) {
        const maskedPoints = points.filter(point => point.mask);
        const imageData = ctx.createImageData(width, height);

        // Draw regular masks
        if (maskedPoints.length > 0) {
            const masks = await Promise.all(
                maskedPoints.map(point => this.decodeMask(point.mask, width, height))
            );

            masks.forEach((maskData, idx) => {
                const colorType = colorTypes[maskedPoints[idx].colorType || 0];
                const [b, g, r] = colorType.color;
                for (let i = 0; i < maskData.data.length; i += 4) {
                    if (maskData.data[i] > 0) {
                        imageData.data[i] = r;
                        imageData.data[i + 1] = g;
                        imageData.data[i + 2] = b;
                        imageData.data[i + 3] = 255;
                    }
                }
            });
        }

        // Draw highlight mask if exists
        if (highlightMask) {
            const highlightMaskData = await this.decodeMask(highlightMask, width, height);
            for (let i = 0; i < highlightMaskData.data.length; i += 4) {
                if (highlightMaskData.data[i] > 0) {
                    imageData.data[i] = 255;     // R
                    imageData.data[i + 1] = 255; // G
                    imageData.data[i + 2] = 0;   // B
                    imageData.data[i + 3] = 180; // A (semi-transparent)
                }
            }
        }

        ctx.putImageData(imageData, 0, 0);
    },

    /**
     * Draw point markers on canvas
     * @param {CanvasRenderingContext2D} ctx - Canvas context
     * @param {Array} points - Array of point objects with {x, y}
     * @param {Array} pointColors - Array of color strings for markers
     */
    drawPointMarkers(ctx, points, pointColors) {
        points.forEach((point, i) => {
            const color = pointColors[i % pointColors.length];
            ctx.fillStyle = color;
            ctx.strokeStyle = 'white';
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.arc(point.x, point.y, 6, 0, 2 * Math.PI);
            ctx.fill();
            ctx.stroke();
        });
    },

    /**
     * Setup overlay interactions (zoom, pan, drag, opacity)
     * @param {Object} config - Configuration object with DOM elements and callbacks
     */
    setupOverlayInteractions(config) {
        const {
            opacitySlider,
            opacityValue,
            overlayImage,
            overlayContainer,
            baseImage,
            onOverlayClick,
            onDisplayUpdate,
            zoomState
        } = config;

        // Setup opacity slider
        overlayImage.style.opacity = opacitySlider.value / 100;
        opacityValue.textContent = opacitySlider.value + '%';

        opacitySlider.addEventListener('input', (e) => {
            overlayImage.style.opacity = e.target.value / 100;
            opacityValue.textContent = e.target.value + '%';
        });

        // Setup click handler for overlay
        if (onOverlayClick) {
            overlayImage.addEventListener('click', (e) => {
                const rect = overlayImage.getBoundingClientRect();
                const x = Math.floor((e.clientX - rect.left) * (overlayImage.naturalWidth / rect.width));
                const y = Math.floor((e.clientY - rect.top) * (overlayImage.naturalHeight / rect.height));
                onOverlayClick(x, y);
            });
        }

        // Initialize zoom
        zoomState.level = 1;
        baseImage.style.width = overlayImage.style.width = '100%';

        // Setup zoom with mouse wheel
        const zoomHandler = (e) => {
            e.preventDefault();
            zoomState.level = Math.min(Math.max(0.5, zoomState.level + e.deltaY * -0.001), 5);
            baseImage.style.width = overlayImage.style.width = (zoomState.level * 100) + '%';
            if (onDisplayUpdate) onDisplayUpdate();
        };
        
        overlayContainer.addEventListener('wheel', zoomHandler, { passive: false });

        // Prevent context menu on right-click
        overlayContainer.addEventListener('contextmenu', (e) => {
            e.preventDefault();
            return false;
        });

        // Setup drag to pan with right mouse button
        overlayContainer.addEventListener('mousedown', (e) => {
            if (e.target === opacitySlider) return;
            
            // Only enable dragging on right mouse button (button 2)
            if (e.button === 2) {
                e.preventDefault();
                zoomState.isDragging = true;
                zoomState.startX = e.pageX - overlayContainer.offsetLeft;
                zoomState.startY = e.pageY - overlayContainer.offsetTop;
                zoomState.scrollLeft = overlayContainer.scrollLeft;
                zoomState.scrollTop = overlayContainer.scrollTop;
                overlayContainer.style.cursor = 'grabbing';
            }
        });

        overlayContainer.addEventListener('mousemove', (e) => {
            if (!zoomState.isDragging) return;
            e.preventDefault();
            const x = e.pageX - overlayContainer.offsetLeft;
            const y = e.pageY - overlayContainer.offsetTop;
            overlayContainer.scrollLeft = zoomState.scrollLeft - (x - zoomState.startX) * 2;
            overlayContainer.scrollTop = zoomState.scrollTop - (y - zoomState.startY) * 2;
        });

        const stopDrag = () => { 
            zoomState.isDragging = false;
            overlayContainer.style.cursor = 'grab';
        };
        overlayContainer.addEventListener('mouseup', stopDrag);
        overlayContainer.addEventListener('mouseleave', stopDrag);
    },

    /**
     * Reset overlay view to default zoom and position
     * @param {HTMLElement} container - Overlay container
     * @param {Array} images - Array of image elements to reset
     * @param {Object} zoomState - Zoom state object
     */
    resetOverlayView(container, images, zoomState) {
        zoomState.level = 1;
        images.forEach(img => {
            img.style.width = '100%';
        });
        container.scrollLeft = 0;
        container.scrollTop = 0;
    },

    /**
     * Render points list in sidebar
     * @param {Object} config - Configuration object
     * @returns {string} - HTML string for points list
     */
    renderPointsList(config) {
        const { points, pointColors, colorTypes, listType, emojis } = config;

        if (points.length === 0) {
            return '<div style="color: #999; font-size: 11px; text-align: center; padding: 20px;">Click to select regions</div>';
        }

        return points.map((point, i) => {
            const color = pointColors[i % pointColors.length];
            const colorTypeIndex = point.colorType || 0;
            
            const options = colorTypes.map((ct, idx) => {
                const [b, g, r] = ct.color;
                const cssColor = `rgb(${r}, ${g}, ${b})`;
                const emoji = emojis && emojis[idx] ? emojis[idx] + ' ' : '';
                return `<option value="${idx}" ${idx === colorTypeIndex ? 'selected' : ''} data-color="${cssColor}">${emoji}${ct.name}</option>`;
            }).join('');

            return `
                <div class="point-item" style="border-left-color: ${color};">
                    <div class="point-label">
                        <div class="point-color-dot" style="background-color: ${color};"></div>
                        <span style="color: ${color};">Point ${i + 1}</span>
                    </div>
                    <div class="point-controls">
                        <select data-index="${i}" class="${listType}-color-select">
                            ${options}
                        </select>
                        <button data-index="${i}">🗑️</button>
                    </div>
                </div>
            `;
        }).join('');
    },

    /**
     * Setup color indicators for select elements
     * @param {HTMLElement} listContainer - Container element with select elements
     * @param {string} selectClass - CSS class for select elements
     */
    setupColorIndicators(listContainer, selectClass) {
        listContainer.querySelectorAll(`.${selectClass}`).forEach(select => {
            const updateBackground = () => {
                const selectedOption = select.options[select.selectedIndex];
                if (selectedOption) {
                    select.style.background = `linear-gradient(to right, ${selectedOption.dataset.color} 0%, ${selectedOption.dataset.color} 20px, white 20px)`;
                }
            };
            
            updateBackground();
            select.addEventListener('change', updateBackground);
        });
    },

    /**
     * Update canvas overlay display
     * @param {Object} config - Configuration object
     */
    async updateOverlayDisplay(config) {
        const { canvas, overlayImage, points, colorTypes, pointColors, highlightMask, onComplete } = config;
        
        if (!overlayImage.naturalWidth || !overlayImage.naturalHeight) return;

        canvas.width = overlayImage.naturalWidth;
        canvas.height = overlayImage.naturalHeight;
        canvas.style.width = overlayImage.clientWidth + 'px';
        canvas.style.height = overlayImage.clientHeight + 'px';

        const ctx = canvas.getContext('2d');
        ctx.clearRect(0, 0, canvas.width, canvas.height);

        await this.drawMasksOnCanvas(ctx, points, colorTypes, canvas.width, canvas.height, highlightMask);
        this.drawPointMarkers(ctx, points, pointColors);

        if (onComplete) onComplete();
    }
};
