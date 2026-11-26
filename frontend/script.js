/**
 * ==============================================================================
 * DISCOSYNTH AI - FRONTEND APPLICATION LOGIC
 * ==============================================================================
 *
 * DESCRIPTION:
 *   Single-page frontend for the DiscoSynth AI legal intelligence platform.
 *   Communicates with the Flask backend at http://127.0.0.1:5000 via fetch().
 *
 * PAGES (sidebar navigation):
 *   dashboard       - Welcome card, overview stats, quick actions
 *   generator       - Synthetic data generator (POST /api/generate)
 *   classifier      - Single document classification (POST /api/classify)
 *   batch           - Batch CSV classification (POST /api/batch)
 *   analytics       - Classification & document-type statistics (GET /api/analytics)
 *   image-generator - AI image generation via Stability AI (POST /api/generate-image)
 *
 * GLOBAL STATE:
 *   overviewChart, analyticsChart, documentChart - Chart.js instances
 *
 * KEY FUNCTIONS:
 *   showPage(pageId)          - Switches the active page section
 *   showMessage(id, msg, type)- Renders a success/error result box
 *   createTable(id, records)  - Renders an HTML table from record objects
 *   checkServer()             - Polls /api/health for connectivity
 *   loadAnalytics()           - Fetches /api/analytics and updates stats
 *   drawCharts(data)          - Renders Chart.js charts from analytics data
 *
 * BACKEND ENDPOINTS USED:
 *   GET  /api/health
 *   POST /api/generate
 *   POST /api/classify
 *   POST /api/batch
 *   GET  /api/analytics
 *   POST /api/generate-image
 */

let overviewChart = null;
let analyticsChart = null;
let documentChart = null;

// =====================================
// 1. PAGE NAVIGATION
// =====================================

function showPage(pageId) {
    document.querySelectorAll(".page").forEach(page => {
        page.classList.toggle("active", page.id === pageId);
    });

    document.querySelectorAll(".sidebar nav a").forEach(link => {
        link.classList.toggle("active", link.dataset.page === pageId);
    });

    const titles = {
        dashboard: "Dashboard",
        generator: "Synthetic Data Generator",
        classifier: "Document Classifier",
        batch: "Batch Classification",
        analytics: "Analytics",
        "image-generator": "AI Image Generator"
    };

    const title = document.getElementById("pageTitle");
    if (title) title.textContent = titles[pageId] || "DiscoSynth AI";

    if (pageId === "analytics") loadAnalytics();
}

window.showPage = showPage;

// =====================================
// 2. DISPLAY RESULTS
// =====================================

function showMessage(id, message, type = "success") {
    const element = document.getElementById(id);
    if (!element) return;

    element.className = `result-box ${type}`;
    element.innerHTML = message;
    element.style.display = "block";
}

function createTable(id, records) {
    const container = document.getElementById(id);
    if (!container) return;

    if (!records || records.length === 0) {
        container.innerHTML = "<p>No records available.</p>";
        return;
    }

    const columns = Object.keys(records[0]);

    let html = `
        <div class="table-container">
        <table>
        <thead><tr>
        ${columns.map(col => `<th>${col}</th>`).join("")}
        </tr></thead><tbody>
    `;

    records.forEach(record => {
        html += "<tr>";

        columns.forEach(col => {
            html += `<td>${record[col] ?? ""}</td>`;
        });

        html += "</tr>";
    });

    html += "</tbody></table></div>";
    container.innerHTML = html;
}

// =====================================
// 3. BACKEND CONNECTION
// =====================================

async function checkServer() {
    const status = document.getElementById("serverStatus");

    try {
        const response = await fetch("/api/health");
        const data = await response.json();

        if (!response.ok) throw new Error("Backend unavailable");

        if (status) {
            status.textContent = "● Backend Connected";
            status.style.color = "#15803d";
        }
    } catch (error) {
        if (status) {
            status.textContent = "● Backend Disconnected";
            status.style.color = "#dc2626";
        }
    }
}

// =====================================
// 4. SYNTHETIC DATA GENERATOR
// =====================================

const generatorForm = document.getElementById("generatorForm");

if (generatorForm) {
    generatorForm.addEventListener("submit", async event => {
        event.preventDefault();

        const button = generatorForm.querySelector("button");
        const number = Number(
            document.getElementById("recordCount").value
        );

        button.disabled = true;
        button.textContent = "Generating...";

        try {
            const response = await fetch("/api/generate", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ number })
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.message || "Generation failed.");
            }

            showMessage("generatorResult", `
                <h3>Generation Successful!</h3>
                <p>Total Records: ${data.total_records}</p>
                <p>Relevant: ${data.relevant}</p>
                <p>Not Relevant: ${data.not_relevant}</p>
                <p><a href="${data.download_url}">Download CSV File</a></p>
            `);

            createTable("generatorTable", data.records);
            loadAnalytics();

        } catch (error) {
            showMessage(
                "generatorResult",
                error.message || "Generation failed.",
                "error"
            );
        } finally {
            button.disabled = false;
            button.textContent = "Generate Data";
        }
    });
}

// =====================================
// 5. SINGLE DOCUMENT CLASSIFICATION
// =====================================

const classifierForm = document.getElementById("classifierForm");

if (classifierForm) {
    classifierForm.addEventListener("submit", async event => {
        event.preventDefault();

        const button = classifierForm.querySelector("button");

        const payload = {
            Document_Type: document.getElementById("documentType").value,
            Confidentiality: document.getElementById("confidentiality").value,
            Keywords: document.getElementById("keywords").value,
            File_Size_KB: Number(document.getElementById("fileSize").value),
            Case_Related: document.getElementById("caseRelated").value === "yes",
            Privilege_Flag: document.getElementById("privilegeFlag").value === "yes"
        };

        button.disabled = true;
        button.textContent = "Classifying...";

        try {
            const response = await fetch("/api/classify", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.message || "Classification failed.");
            }

            showMessage("classificationResult", `
                <h3>Classification Successful!</h3>
                <p><strong>Prediction:</strong> ${data.prediction}</p>
                <p><strong>Confidence:</strong> ${data.confidence}%</p>
                <p>${data.message || ""}</p>
            `);

        } catch (error) {
            showMessage(
                "classificationResult",
                error.message || "Classification failed.",
                "error"
            );
        } finally {
            button.disabled = false;
            button.textContent = "Classify Document";
        }
    });
}

// =====================================
// 6. BATCH CSV CLASSIFICATION
// =====================================

const batchButton = document.getElementById("batchBtn");

if (batchButton) {
    batchButton.addEventListener("click", async () => {
        const fileInput = document.getElementById("csvFile");

        if (!fileInput.files.length) {
            showMessage(
                "batchResult",
                "Please select a CSV file first.",
                "error"
            );
            return;
        }

        const formData = new FormData();
        formData.append("file", fileInput.files[0]);

        batchButton.disabled = true;
        batchButton.textContent = "Processing...";

        try {
            const response = await fetch("/api/batch", {
                method: "POST",
                body: formData
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.message || "Batch processing failed.");
            }

            showMessage("batchResult", `
                <h3>Batch Classification Complete!</h3>
                <p>Total Records: ${data.total_records}</p>
                <p>Relevant: ${data.relevant}</p>
                <p>Not Relevant: ${data.not_relevant}</p>
                <p><a href="${data.download_url}">Download Results CSV</a></p>
            `);

            createTable("batchTable", data.records);

        } catch (error) {
            showMessage(
                "batchResult",
                error.message || "Batch processing failed.",
                "error"
            );
        } finally {
            batchButton.disabled = false;
            batchButton.textContent = "Start Batch Classification";
        }
    });
}

// =====================================
// 7. ANALYTICS
// =====================================

async function loadAnalytics() {
    try {
        const response = await fetch("/api/analytics");
        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.message || "Analytics unavailable.");
        }

        const classification = data.classification || {};
        const relevant = classification["Relevant"] || 0;
        const notRelevant = classification["Not Relevant"] || 0;

        const updateText = (id, value) => {
            const element = document.getElementById(id);
            if (element) element.textContent = value;
        };

        updateText("totalRecords", data.total_records);
        updateText("relevantCount", relevant);
        updateText("notRelevantCount", notRelevant);

        updateText("analyticsTotal", data.total_records);
        updateText("analyticsRelevant", relevant);
        updateText("analyticsNotRelevant", notRelevant);

        drawCharts(data);

    } catch (error) {
        console.error("Analytics error:", error);
    }
}

// =====================================
// 8. ANALYTICS CHARTS
// =====================================

function drawCharts(data) {
    if (typeof Chart === "undefined") return;

    const classification = data.classification || {};
    const relevant = classification["Relevant"] || 0;
    const notRelevant = classification["Not Relevant"] || 0;

    const labels = ["Relevant", "Not Relevant"];
    const values = [relevant, notRelevant];

    function createChart(
        canvasId,
        previousChart,
        type,
        chartLabels,
        chartValues,
        label
    ) {
        const canvas = document.getElementById(canvasId);
        if (!canvas) return previousChart;

        if (previousChart) previousChart.destroy();

        return new Chart(canvas, {
            type: type,
            data: {
                labels: chartLabels,
                datasets: [{
                    label: label,
                    data: chartValues,
                    backgroundColor: ["#16a34a", "#f59e0b"],
                    borderWidth: 1
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: true,
                aspectRatio: 2,
                plugins: {
                    legend: {
                        position: "bottom"
                    }
                },
                scales: type === "bar" ? {
                    y: {
                        beginAtZero: true
                    }
                } : {}
            }
        });
    }

    overviewChart = createChart(
        "overviewChart",
        overviewChart,
        "doughnut",
        labels,
        values,
        "Classification"
    );

    analyticsChart = createChart(
        "analyticsChart",
        analyticsChart,
        "bar",
        labels,
        values,
        "Document Count"
    );

    const documentTypes = data.document_types || {};

    documentChart = createChart(
        "documentChart",
        documentChart,
        "bar",
        Object.keys(documentTypes),
        Object.values(documentTypes),
        "Documents by Type"
    );
}

// =====================================
// 9. REFRESH ANALYTICS
// =====================================

const refreshButton = document.getElementById("refreshAnalytics");

if (refreshButton) {
    refreshButton.addEventListener("click", loadAnalytics);
}

// =====================================
// 10. STABILITY AI IMAGE GENERATOR
// =====================================

const imageGeneratorForm = document.getElementById("imageGeneratorForm");

if (imageGeneratorForm) {
    imageGeneratorForm.addEventListener("submit", async event => {
        event.preventDefault();

        const prompt = document.getElementById("imagePrompt").value.trim();

        const button = document.getElementById("generateImageBtn");
        const result = document.getElementById("imageGeneratorResult");
        const imageContainer = document.getElementById("generatedImageContainer");
        const generatedImage = document.getElementById("generatedImage");
        const downloadLink = document.getElementById("downloadGeneratedImage");

        if (!prompt) {
            showMessage(
                "imageGeneratorResult",
                "Please enter an image description.",
                "error"
            );
            return;
        }

        button.disabled = true;
        button.textContent = "Generating Image...";

        imageContainer.classList.add("hidden");

        showMessage(
            "imageGeneratorResult",
            "Your image is being generated. Please wait...",
            "success"
        );

        try {
            const response = await fetch("/api/generate-image", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    prompt: prompt
                })
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(
                    data.message || "AI image generation failed."
                );
            }

            if (!data.image_url) {
                throw new Error("The backend did not return an image URL.");
            }

            generatedImage.src = data.image_url;

            downloadLink.href = data.image_url;

            imageContainer.classList.remove("hidden");

            showMessage(
                "imageGeneratorResult",
                "<h3>Image Generated Successfully!</h3><p>Your AI-generated image is ready.</p>",
                "success"
            );

        } catch (error) {
            showMessage(
                "imageGeneratorResult",
                error.message || "Unable to generate image. Please try again.",
                "error"
            );

        } finally {
            button.disabled = false;
            button.textContent = "✦ Generate Image";
        }
    });
}

// =====================================
// 11. SIDEBAR NAVIGATION
// =====================================

document.querySelectorAll(".sidebar nav a").forEach(link => {
    link.addEventListener("click", event => {
        event.preventDefault();
        showPage(link.dataset.page);
    });
});

// =====================================
// 12. START APPLICATION
// =====================================

checkServer();
loadAnalytics();
