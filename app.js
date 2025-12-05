const imageInput = document.getElementById('imageInput');
const preview = document.getElementById('preview');
const analyzeBtn = document.getElementById('analyzeBtn');
const resultDiv = document.getElementById('result');
const resultBox = document.getElementById('result-box');  // إضافة النتيجة في الـ result-box

let session;
let inputName = '';
let outputName = '';

const classes = [
    'Melanoma',
    'Basal Cell Carcinoma',
    'Actinic Keratosis',
    'Benign Keratosis',
    'Vascular Lesions',
    'Dermatofibroma',
    'Nevus'
];

const classDescriptions = {
    'Melanoma': 'نوع خطير من سرطان الجلد، يظهر عادة على شكل بقعة داكنة أو غير منتظمة. يحتاج لتقييم طبي عاجل.',
    'Basal Cell Carcinoma': 'نوع من سرطان الجلد البسيط، عادة ينمو ببطء ويظهر على الوجه أو الرقبة.',
    'Actinic Keratosis': 'بقع خشنة على الجلد بسبب التعرض للشمس، غالباً على الوجه أو اليدين، يمكن أن تتحول لمشكلة لو لم تُتابع.',
    'Benign Keratosis': 'بقع جلدية حميدة، لونها بني أو أسود، غير خطيرة.',
    'Vascular Lesions': 'تجمعات أو بقع دموية على الجلد، غالبًا حميدة، تظهر بلون أحمر أو أزرق.',
    'Dermatofibroma': 'بقعة صلبة صغيرة، غالبًا على الساقين أو الذراعين، حميدة وغير مؤذية.',
    'Nevus': 'شامة أو خال طبيعي على الجلد، عادة حميد ويظهر بألوان مختلفة.'
};

imageInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) {
        const reader = new FileReader();
        reader.onload = function (event) {
            preview.src = event.target.result;
            preview.style.display = 'block';
        }
        reader.readAsDataURL(file);
    }
});

async function init() {
    session = await ort.InferenceSession.create('model.onnx');
    inputName = session.inputNames[0];
    outputName = session.outputNames[0];
    console.log('Input name:', inputName);
    console.log('Output name:', outputName);
}

async function analyzeImage() {
    if (!imageInput.files || imageInput.files.length === 0) {
        alert('الرجاء رفع صورة أولاً');
        return;
    }

    const file = imageInput.files[0];
    const reader = new FileReader();
    reader.onload = function (event) {
        const img = new Image();
        img.src = event.target.result;
        img.onload = async () => {
            const tensor = preprocess(img);
            const feeds = {};
            feeds[inputName] = tensor;
            const results = await session.run(feeds);
            const output = results[outputName].data;
            const maxIndex = output.indexOf(Math.max(...output));
            const className = classes[maxIndex];
            const confidence = Math.round(output[maxIndex] * 100);
            
            // إظهار النتيجة في المربع
            resultBox.style.display = 'block';  // تأكيد ظهور المربع
            resultDiv.innerHTML = `التصنيف: ${className} (Confidence: ${confidence}%)<br>${classDescriptions[className]}`;
        }
    }
    reader.readAsDataURL(file);
}

function preprocess(img) {
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    canvas.width = 224;
    canvas.height = 224;
    ctx.drawImage(img, 0, 0, 224, 224);
    const imageData = ctx.getImageData(0, 0, 224, 224);
    const data = imageData.data;
    const arr = new Float32Array(1 * 224 * 224 * 3); // N,H,W,C
    for (let i = 0; i < 224 * 224; i++) {
        arr[i * 3] = data[i * 4] / 255.0;       // R
        arr[i * 3 + 1] = data[i * 4 + 1] / 255.0; // G
        arr[i * 3 + 2] = data[i * 4 + 2] / 255.0; // B
    }
    return new ort.Tensor('float32', arr, [1, 224, 224, 3]);
}

analyzeBtn.addEventListener('click', analyzeImage);
init();
