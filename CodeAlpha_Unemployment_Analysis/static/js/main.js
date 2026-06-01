document.addEventListener('DOMContentLoaded', () => {
    // 1. Tab Switching Functionality
    const tabBtns = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');

    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            // Remove active class from all buttons and contents
            tabBtns.forEach(b => b.classList.remove('active'));
            tabContents.forEach(c => c.classList.remove('active'));

            // Add active to clicked button and targeted tab content
            btn.classList.add('active');
            const tabId = btn.getAttribute('data-tab');
            document.getElementById(tabId).classList.add('active');
        });
    });

    // 2. AJAX Form Submission for Prediction
    const form = document.getElementById('unemployment-form');
    const predictionBox = document.getElementById('prediction-result-box');
    const predictedRateText = document.getElementById('predicted-rate');
    const locationText = document.getElementById('pred-location');

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        // Show loading state / hide result box
        predictionBox.style.display = 'block';
        predictionBox.innerHTML = `
            <div style="font-size: 2rem; margin-bottom: 0.5rem; animation: spin 1s linear infinite;">⏳</div>
            <p style="color: var(--text-secondary);">Calculating expected unemployment rate...</p>
        `;

        const formData = {
            region: document.getElementById('region').value,
            area: document.getElementById('area').value,
            employed: parseFloat(document.getElementById('employed').value),
            participation: parseFloat(document.getElementById('participation').value),
            year: parseInt(document.getElementById('year').value),
            month: parseInt(document.getElementById('month').value)
        };

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(formData)
            });

            if (!response.ok) {
                throw new Error('Prediction API failed');
            }

            const data = await response.json();
            
            // Render the prediction output
            predictionBox.innerHTML = `
                <div class="pred-val">${data.predicted_rate.toFixed(2)}%</div>
                <div class="pred-desc">Predicted Unemployment Rate for ${data.area} ${data.region} (${data.month}/${data.year})</div>
                <div style="font-size: 0.85rem; color: var(--text-secondary); margin-top: 0.5rem;">
                    Mapped Zone: ${data.zone} | Lat/Long: ${data.latitude.toFixed(2)}, ${data.longitude.toFixed(2)}
                </div>
            `;

        } catch (error) {
            console.error('Error getting prediction:', error);
            predictionBox.innerHTML = `
                <div style="font-size: 2rem; margin-bottom: 0.5rem; color: #ef4444;">⚠️</div>
                <p style="color: #ef4444; font-size: 0.9rem;">Error running prediction pipeline. Please check input parameters.</p>
            `;
        }
    });
});

// Injection of loader spinner keyframes
const style = document.createElement('style');
style.textContent = `
    @keyframes spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
`;
document.head.appendChild(style);
