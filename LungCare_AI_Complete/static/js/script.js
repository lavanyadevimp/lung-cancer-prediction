
const fileInput = document.getElementById("fileInput");

const preview = document.getElementById("preview");

const uploadForm = document.getElementById("uploadForm");

const analyzeButton = document.getElementById("analyzeButton");

const loadingMessage = document.getElementById("loadingMessage");

let previewURL = null;

fileInput.addEventListener("change", function () {

    const file = this.files[0];

    if (previewURL) {

        URL.revokeObjectURL(previewURL);

        previewURL = null;

    }

    preview.hidden = true;

    if (!file) return;

    const allowedTypes = [
        "image/jpeg",
        "image/png"
    ];

    if (!allowedTypes.includes(file.type)) {

        alert("Please select a JPG or PNG image.");

        this.value = "";

        return;

    }

    if (file.size > 10 * 1024 * 1024) {

        alert("Image must be smaller than 10 MB.");

        this.value = "";

        return;

    }

    previewURL = URL.createObjectURL(file);

    preview.src = previewURL;

    preview.hidden = false;

});

uploadForm.addEventListener("submit", function () {

    if (!fileInput.files.length) return;

    analyzeButton.disabled = true;

    analyzeButton.textContent = "Analyzing...";

    loadingMessage.hidden = false;

});

window.addEventListener("pageshow", function () {

    analyzeButton.disabled = false;

    analyzeButton.textContent = "Analyze CT Image";

    loadingMessage.hidden = true;

});

const results = document.getElementById("results");

if (results) {

    results.scrollIntoView({
        behavior: "smooth"
    });

}
