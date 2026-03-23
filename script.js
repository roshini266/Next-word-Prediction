let datasetText = ""
let model
let tokenizer = {}
let index_word = {}
let vocabSize = 0
let sequenceLength = 3
let trained = false

// ✅ NEW: exact mapping for perfect prediction
let exactModel = {}

document.getElementById("fileInput").addEventListener("change", function (e) {

    const reader = new FileReader()

    reader.onload = function (ev) {

        datasetText = ev.target.result
            .toLowerCase()
            .replace(/[^a-zA-Z0-9\s]/g, " ")
            .replace(/\s+/g, " ")
            .trim()

        document.getElementById("statusBox").innerText = "Dataset Loaded ✅"
    }

    reader.readAsText(e.target.files[0])
})

function createTokenizer(words) {
    tokenizer = {}
    index_word = {}

    let unique = [...new Set(words)]

    unique.forEach((word, i) => {
        tokenizer[word] = i + 1
        index_word[i + 1] = word
    })

    vocabSize = unique.length + 1
}

async function trainModel() {

    if (!datasetText) {
        alert("Upload dataset first")
        return
    }

    const words = datasetText.split(" ").filter(w => w.length > 0)

    createTokenizer(words)

    let sequences = []
    let labels = []

    // ✅ BUILD EXACT MODEL (like memory)
    exactModel = {}

    for (let i = 0; i < words.length - sequenceLength; i++) {

        let key = words[i] + " " + words[i + 1] + " " + words[i + 2]
        let nextWord = words[i + 3]

        if (!exactModel[key]) exactModel[key] = {}
        if (!exactModel[key][nextWord]) exactModel[key][nextWord] = 0

        exactModel[key][nextWord]++

        // LSTM data
        let seq = [
            tokenizer[words[i]],
            tokenizer[words[i + 1]],
            tokenizer[words[i + 2]]
        ]

        let label = tokenizer[nextWord]

        sequences.push(seq)
        labels.push(label)
    }

    const xs = tf.tensor2d(sequences)
    const ys = tf.oneHot(tf.tensor1d(labels, 'int32'), vocabSize)

    model = tf.sequential()

    model.add(tf.layers.embedding({
        inputDim: vocabSize,
        outputDim: 16,
        inputLength: sequenceLength
    }))

    model.add(tf.layers.lstm({ units: 64 }))

    model.add(tf.layers.dense({
        units: vocabSize,
        activation: 'softmax'
    }))

    model.compile({
        loss: 'categoricalCrossentropy',
        optimizer: 'adam'
    })

    document.getElementById("statusBox").innerText = "Training Started... ⏳"

    await model.fit(xs, ys, {
        epochs: 30,
        batchSize: 16
    })

    trained = true
    document.getElementById("statusBox").innerText = "Training Completed ✅"
}

async function predictNext() {

    if (!trained) {
        alert("Train model first ❌")
        return
    }

    const input = document.getElementById("inputText")
        .value
        .toLowerCase()
        .trim()

    const words = input.split(" ").filter(w => w.length > 0)

    if (words.length !== sequenceLength) {
        document.getElementById("predictionBox").innerText =
            "Enter exactly 3 words ⚠️"
        return
    }

    const key = words.join(" ")

    // ✅ STEP 1: Exact match (100% correct)
    if (exactModel[key]) {

        let options = exactModel[key]

        let bestWord = ""
        let bestCount = 0

        for (let w in options) {
            if (options[w] > bestCount) {
                bestCount = options[w]
                bestWord = w
            }
        }

        document.getElementById("predictionBox").innerText =
            "Next Word: " + bestWord + " ✅"

        return
    }

    // ✅ STEP 2: fallback to LSTM
    let seq = words.map(w => tokenizer[w] || 0)

    const prediction = model.predict(tf.tensor2d([seq]))
    const index = prediction.argMax(1).dataSync()[0]

    const nextWord = index_word[index] || "Not Found"

    document.getElementById("predictionBox").innerText =
        "Next Word (AI): " + nextWord
}