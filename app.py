import streamlit as st
import torch
import os
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM
import requests
from io import BytesIO

# Set page config
st.set_page_config(
    page_title="MediLens - Emergency Diagnostics",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI and auto-scroll
st.markdown("""
    <style>
    .chat-image {
        max-width: 250px;
        max-height: 250px;
        object-fit: contain;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        margin: 10px 0;
    }
    .stChatInputContainer > div {
        border-radius: 20px;
    }
    .model-info {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 8px;
        margin: 10px 0;
    }
    /* Auto-scroll to bottom */
    .main .block-container {
        padding-bottom: 100px;
    }
    </style>
    <script>
    function scrollToBottom() {
        setTimeout(function() {
            window.parent.document.querySelector('section.main').scrollTo({
                top: window.parent.document.querySelector('section.main').scrollHeight,
                behavior: 'smooth'
            });
        }, 100);
    }
    </script>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model_and_processor(model_name: str):
    """Load BiMediX2-4B model and processor with proper device handling."""
    try:
        # Determine device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
                
        # Load processor
        processor = AutoProcessor.from_pretrained(
            model_name, 
            trust_remote_code=True
        )
        
        # Load model - BiMediX2 uses Phi3V architecture
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch_dtype,
                trust_remote_code=True,
                attn_implementation="eager"  # Avoid flash attention issues
            )
            
            # Move to device after loading
            if torch.cuda.is_available():
                model = model.to(device)
                st.success(f"Model loaded and moved to {device}")
            
        except Exception as loading_error:
            st.warning(f"Standard loading failed: {loading_error}")
            try:
                # Fallback: try with low_cpu_mem_usage
                model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    torch_dtype=torch_dtype,
                    trust_remote_code=True,
                    low_cpu_mem_usage=True,
                    attn_implementation="eager"
                )
                
                if torch.cuda.is_available():
                    model = model.to(device)
                    st.info("Model loaded with low_cpu_mem_usage fallback")
                    
            except Exception as fallback_error:
                raise Exception(f"All loading methods failed: {loading_error} | {fallback_error}")
        
        # Set model to eval mode
        model.eval()
        
        return model, processor, device
        
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        
        # Provide specific troubleshooting
        if "trust_remote_code" in str(e):
            st.warning("Model requires trust_remote_code=True (already enabled)")
        elif "AutoModelForVision2Seq" in str(e):
            st.warning("Try: pip install transformers>=4.48.0")
        elif "flash_attention" in str(e):
            st.info("Flash attention not available, using standard attention")
        
        return None, None, None

def process_image(image: Image.Image) -> Image.Image:
    """Process image for model input."""
    # Convert to RGB if needed
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    image = image.resize((336, 336), Image.LANCZOS)
    
    return image

def generate_response(model, processor, prompt: str, image: Image.Image = None, 
                     max_new_tokens: int = 512, temperature: float = 0.7, top_p: float = 0.9):
    """Generate response using BiMediX2-4B multimodal capabilities."""
    try:
        # Apply DynamicCache fix for transformers>=4.48
        try:
            from transformers.cache_utils import DynamicCache
            if not hasattr(DynamicCache, 'get_max_length'):
                def get_max_length(self):
                    if hasattr(self, 'get_max_cache_shape'):
                        return self.get_max_cache_shape()[1]
                    return 2048
                DynamicCache.get_max_length = get_max_length
        except Exception:
            pass
        
        # Process inputs
        if image is not None:
            # For multimodal input - use BiMediX2 conversation format
            processed_image = process_image(image)
            
            # BiMediX2 uses conversation format similar to Phi-3-Vision
            formatted_prompt = f"<|user|>\n<|image_1|>\n{prompt}<|end|>\n<|assistant|>\n"
            
            inputs = processor(
                text=formatted_prompt,
                images=processed_image,
                return_tensors="pt"
            )
        else:
            # For text-only input
            formatted_prompt = f"<|user|>\n{prompt}<|end|>\n<|assistant|>\n"
            inputs = processor(
                text=formatted_prompt,
                return_tensors="pt"
            )
        
        # Move inputs to same device as model
        device = next(model.parameters()).device
        inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        
        # Generate response with cache disabled as fallback
        with torch.no_grad():
            try:
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=True if temperature > 0 else False,
                    pad_token_id=processor.tokenizer.eos_token_id,
                    eos_token_id=processor.tokenizer.eos_token_id,
                    use_cache=True
                )
            except Exception:
                # Fallback without cache
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=True if temperature > 0 else False,
                    pad_token_id=processor.tokenizer.eos_token_id,
                    eos_token_id=processor.tokenizer.eos_token_id,
                    use_cache=False
                )
        
        # Decode response - get only new tokens
        input_token_length = inputs['input_ids'].shape[1]
        generated_text = processor.batch_decode(
            generated_ids[:, input_token_length:], 
            skip_special_tokens=True
        )[0]
        
        # Clean up response
        response = generated_text.strip()
        
        # Remove conversation tokens if present
        if response.startswith('<|assistant|>'):
            response = response[len('<|assistant|>'):].strip()
        if response.endswith('<|end|>'):
            response = response[:-len('<|end|>')].strip()
        
        return response if response else "I apologize, but I couldn't generate a proper response. Please try rephrasing your question."
        
    except Exception as e:
        return f"Error generating response: {str(e)}\n\nTry adjusting generation parameters or check if the model is properly loaded."

def main():
    # Header
    st.title("🔬 MediLens")
    st.markdown("**Real-time, Transparent Diagnostics for Emergency Cases**")
    st.markdown("*Integrating multimodal patient data (text, X-rays, CT scans) to reduce specialist dependency and improve clinical decision-making in resource-limited settings*")
    st.markdown("---")
    
    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Model selection
        model_name = st.selectbox(
            "Model",
            ["MBZUAI/BiMediX2-4B"],
            help="BiMediX2-4B multimodal medical model for diagnostics"
        )
        
        # Generation parameters
        st.subheader("Generation Settings")
        max_new_tokens = st.slider("Max New Tokens", 100, 1024, 512, 50)
        temperature = st.slider("Temperature", 0.0, 2.0, 0.7, 0.1)
        top_p = st.slider("Top-p", 0.1, 1.0, 0.9, 0.05)
        
        # System info
        st.subheader("📊 System Info")
        if torch.cuda.is_available():
            st.success(f"✅ GPU: {torch.cuda.get_device_name()}")
        else:
            st.info("💻 CPU Mode")

         # Model status
        if hasattr(st.session_state, 'model'):
            st.success("🟢 Model Ready")
        else:
            st.warning("🟡 Model Not Loaded")
                
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
        
    # Load model and example prompts section
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Load model button
        if st.button("🔄 Load Model", type="primary"):
            with st.spinner("Loading diagnostics model..."):
                model, processor, device = load_model_and_processor(model_name)
                if model and processor:
                    st.session_state.model = model
                    st.session_state.processor = processor
                    st.session_state.device = device
                    st.success("✅ Model loaded successfully!")
                    st.balloons()
    
    with col2:
        # Example prompts dropdown
        example_options = [
            "Select an example...",
            "Analyze this emergency scan for immediate findings",
            "Identify critical abnormalities in this imaging study", 
            "Provide differential diagnosis for this case",
            "What urgent interventions should be considered?",
            "Describe pathological findings requiring immediate attention"
        ]
        
        selected_example = st.selectbox(
            "💡 Example Scenarios",
            options=example_options,
            key="example_dropdown"
        )
        
        if selected_example != "Select an example...":
            st.session_state.selected_prompt = selected_example
            # Reset dropdown to default
            st.session_state.example_dropdown = "Select an example..."
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message.get("image"):
                st.image(message["image"], caption="Medical Imaging", width=250)
            st.markdown(message["content"])
    
    # Auto-scroll JavaScript trigger
    if st.session_state.messages:
        st.markdown("""
            <script>
            scrollToBottom();
            </script>
        """, unsafe_allow_html=True)
    
    # File uploader with dynamic key - positioned after chat messages
    uploaded_file = st.file_uploader(
        "📎 Upload Medical Imaging (X-ray, CT, MRI)",
        type=["jpg", "jpeg", "png", "bmp", "tiff"],
        help="Upload medical imaging for real-time analysis",
        key=f"uploader_{len(st.session_state.messages)}",
        label_visibility="collapsed"
    )
    
    # Chat input
    prompt = st.chat_input("Describe symptoms, upload scans, or ask for emergency diagnostic assistance...")
    
    # Handle example prompt selection
    if hasattr(st.session_state, 'selected_prompt'):
        prompt = st.session_state.selected_prompt
        del st.session_state.selected_prompt
    
    if prompt:
        # Process uploaded image
        image = None
        if uploaded_file:
            try:
                image = Image.open(uploaded_file)
                st.success(f"✅ Medical imaging loaded: {uploaded_file.name}")
            except Exception as e:
                st.error(f"Error loading image: {e}")
        
        # Add user message
        user_message = {
            "role": "user",
            "content": prompt,
            "image": image
        }
        st.session_state.messages.append(user_message)
        
        # Display user message
        with st.chat_message("user"):
            if image:
                st.image(image, caption="Patient Imaging", width=250)
            st.markdown(prompt)
        
        # Generate response
        if hasattr(st.session_state, 'model') and hasattr(st.session_state, 'processor'):
            with st.chat_message("assistant"):
                with st.spinner("Analyzing..."):
                    response = generate_response(
                        st.session_state.model,
                        st.session_state.processor,
                        prompt,
                        image,
                        max_new_tokens,
                        temperature,
                        top_p
                    )
                    
                    st.markdown(response)
                    
                    # Add assistant message
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": response,
                        "image": None
                    })
                    
                    # Trigger auto-scroll after response
                    st.markdown("""
                        <script>
                        scrollToBottom();
                        </script>
                    """, unsafe_allow_html=True)
        else:
            with st.chat_message("assistant"):
                st.error("⚠️ Please load the model first!")
    
    # Sidebar controls
    with st.sidebar:
        st.markdown("---")
        
        # Clear chat
        if st.button("🗑️ Clear Session", type="secondary"):
            st.session_state.messages = []
            st.rerun()
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style="text-align: center; color: #666; font-size: 0.9em;">
            <p>🚨 <strong>Emergency Diagnostic Tool - For clinical decision support only</strong></p>
            <p>Powered by <a href="https://github.com/mbzuai-oryx/BiMediX2" target="_blank">BiMediX2</a> | Not a replacement for professional medical judgment</p>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
