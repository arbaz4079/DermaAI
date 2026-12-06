
const imageInput = document.getElementById("image");
const preview = document.getElementById("imagePreview");
const previewContainer = document.getElementById("previewContainer");

imageInput.addEventListener("change", function () {
    const file = this.files[0];

    previewContainer.style.display = "none";

    if (!file) {
        return;
    }

    const allowedTypes = ["image/jpeg", "image/png"];

    if (!allowedTypes.includes(file.type)) {
        alert("Please select a JPG, JPEG or PNG image.");
        this.value = "";
        return;
    }

    if (file.size > 5 * 1024 * 1024) {
        alert("Image size must not exceed 5 MB.");
        this.value = "";
        return;
    }

    const imageURL = URL.createObjectURL(file);

    preview.src = imageURL;
    previewContainer.style.display = "block";
});
