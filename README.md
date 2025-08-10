# 🔬 MediLens - Emergency Diagnostics

**Real-time, Transparent Diagnostics for Emergency Cases**

MediLens is an AI-powered medical diagnostic tool that integrates multimodal patient data (text, X-rays, CT scans) to reduce specialist dependency and improve clinical decision-making in resource-limited settings. Built with the powerful BiMediX2 multimodal medical model, it provides instant analysis of medical imaging and patient symptoms.

## 🚨 Disclaimer

**This tool is for clinical decision support only and is NOT a replacement for professional medical judgment. Always consult qualified healthcare professionals for medical decisions.**

## 🎞️ Demo Video

https://github.com/user-attachments/assets/4557c574-bd28-4581-9d96-75313934e2a4

## ✨ Features

- **Multimodal Analysis**: Analyze both text symptoms and medical imaging simultaneously
- **Real-time Diagnostics**: Instant AI-powered analysis of emergency cases
- **Multiple Imaging Formats**: Support for X-rays, CT scans, MRI, and other medical imaging formats (JPG, PNG, TIFF, BMP)
- **Interactive Chat Interface**: Conversational interface for easy interaction with the AI model
- **GPU Acceleration**: Optimized for both CPU and GPU environments
- **Customizable Parameters**: Adjustable generation settings for different use cases
- **Emergency Scenarios**: Pre-built example prompts for common emergency situations

## 🛠️ Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-compatible GPU (optional, but recommended for better performance)
- Git (for cloning model repositories)

### Step 1: Clone the Repository

```bash
git clone https://github.com/tahirkhan05/medilens
cd medilens
```

### Step 2: Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 3: Install Python Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Install PyTorch with CUDA Support

```bash
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

### Step 5: Download the BiMediX2 Model

Choose one of the available models:

```bash
# For the 4B parameter model (recommended for most users)
git clone https://huggingface.co/MBZUAI/BiMediX2-4B

# For the 8B parameter model (requires more GPU memory)
git clone https://huggingface.co/MBZUAI/BiMediX2-8B
```

## 🚀 Usage

### Starting the Application

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

### Using MediLens

1. **Load the Model**: Click the "🔄 Load Model" button to initialize the BiMediX2 model
2. **Upload Medical Imaging**: Use the file uploader to add X-rays, CT scans, or other medical images
3. **Enter Symptoms/Questions**: Type your medical query or describe symptoms in the chat input
4. **Get Analysis**: The AI will provide real-time diagnostic insights and recommendations

### Example Scenarios

The application includes pre-built example prompts for common emergency situations:

- "Analyze this emergency scan for immediate findings"
- "Identify critical abnormalities in this imaging study"
- "Provide differential diagnosis for this case"
- "What urgent interventions should be considered?"
- "Describe pathological findings requiring immediate attention"

## 🔧 Configuration

### Generation Parameters

- **Max New Tokens**: Control the length of AI responses (100-1024)
- **Temperature**: Adjust creativity/randomness of responses (0.0-2.0)
- **Top-p**: Fine-tune response diversity (0.1-1.0)

### Model Selection

Currently supports:
- **MBZUAI/BiMediX2-4B**: 4 billion parameter model (recommended)
- **MBZUAI/BiMediX2-8B**: 8 billion parameter model (requires more resources)

## 🏥 Supported Medical Imaging

- **X-rays**: Chest, bone, dental X-rays
- **CT Scans**: Head, chest, abdomen CT scans
- **MRI Images**: Brain, spine, joint MRI scans
- **Other**: Any medical imaging in JPG, PNG, TIFF, or BMP format

## 💻 System Requirements

### Minimum Requirements

- **CPU**: Multi-core processor (Intel i5 or AMD Ryzen 5 equivalent)
- **RAM**: 8GB (16GB recommended)
- **Storage**: 10GB free space for model files
- **GPU**: Optional, but significantly improves performance

### Recommended Requirements

- **CPU**: Intel i7/i9 or AMD Ryzen 7/9
- **RAM**: 16GB or more
- **GPU**: NVIDIA RTX 3060 or better with 8GB+ VRAM
- **Storage**: SSD with 20GB+ free space

## 🔬 Technical Details

### Architecture

MediLens is built on:
- **Frontend**: Streamlit for the web interface
- **Backend**: PyTorch and Transformers for AI model execution
- **AI Model**: BiMediX2 multimodal medical AI model
- **Image Processing**: PIL for medical image preprocessing

## 🐛 Troubleshooting

### Common Issues

1. **Model Loading Errors**
   - Ensure you have sufficient RAM/VRAM
   - Try the CPU fallback mode if GPU loading fails
   - Verify model files are properly downloaded

2. **CUDA Errors**
   - Install the correct PyTorch version for your CUDA version
   - Check GPU compatibility and available memory

3. **Memory Issues**
   - Reduce max_new_tokens parameter
   - Use the 4B model instead of 8B
   - Enable low_cpu_mem_usage mode

## 📚 References

- [BiMediX2 GitHub Repository](https://github.com/mbzuai-oryx/BiMediX2)
- [BiMediX2 Hugging Face Collection](https://huggingface.co/collections/MBZUAI/bimedix2-675ee7528464dfd03f746127)
- [MBZUAI BiMediX2-4B Model](https://huggingface.co/MBZUAI/BiMediX2-4B)
- [MBZUAI BiMediX2-8B Model](https://huggingface.co/MBZUAI/BiMediX2-8B)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

---

**Made with ❤️ for improving emergency medical care worldwide**
