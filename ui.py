import streamlit as st
import textwrap
from llm import create_db_from_youtube_video_url, get_response_from_query
import time

# Page configuration
st.set_page_config(
    page_title="YouTube ChatMate",
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for amazing UI and animations
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');

    /* Global Styles */
    * {
        font-family: 'Poppins', sans-serif;
    }

    /* Main container animation */
    .main {
        animation: fadeIn 0.8s ease-in;
    }

    @keyframes fadeIn {
        from {
            opacity: 0;
            transform: translateY(20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    /* Title styling with gradient */
    .main-title {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 3.5rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 0.5rem;
        animation: slideDown 0.8s ease-out;
    }

    @keyframes slideDown {
        from {
            opacity: 0;
            transform: translateY(-30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    .subtitle {
        text-align: center;
        color: #888;
        font-size: 1.2rem;
        margin-bottom: 2rem;
        animation: fadeIn 1s ease-in;
    }

    /* Input field styling */
    .stTextInput > div > div > input {
        border-radius: 15px;
        border: 2px solid #e0e0e0;
        padding: 15px 20px;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.05);
    }

    .stTextInput > div > div > input:focus {
        border-color: #667eea;
        box-shadow: 0 5px 20px rgba(102, 126, 234, 0.3);
        transform: translateY(-2px);
    }

    /* Button styling with gradient and animation */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 15px 40px;
        font-size: 1.1rem;
        font-weight: 600;
        cursor: pointer;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        width: 100%;
    }

    .stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 6px 25px rgba(102, 126, 234, 0.6);
    }

    .stButton > button:active {
        transform: translateY(-1px);
    }

    /* Card styling for responses */
    .response-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border-radius: 20px;
        padding: 30px;
        margin: 20px 0;
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.1);
        animation: slideUp 0.6s ease-out;
    }

    @keyframes slideUp {
        from {
            opacity: 0;
            transform: translateY(30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #2d3748 0%, #1a202c 100%);
    }

    /* History card in sidebar */
    .history-card {
        background: rgba(255, 255, 255, 0.1);
        border-radius: 15px;
        padding: 15px;
        margin: 10px 0;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.2);
        animation: fadeIn 0.5s ease-in;
    }

    /* Loading animation */
    .loading {
        display: inline-block;
        width: 20px;
        height: 20px;
        border: 3px solid rgba(102, 126, 234, 0.3);
        border-radius: 50%;
        border-top-color: #667eea;
        animation: spin 1s ease-in-out infinite;
    }

    @keyframes spin {
        to { transform: rotate(360deg); }
    }

    /* Success message */
    .success-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        font-size: 1.2rem;
        margin: 20px 0;
        animation: bounce 0.6s ease;
    }

    @keyframes bounce {
        0%, 100% { transform: translateY(0); }
        50% { transform: translateY(-10px); }
    }

    /* Info box */
    .info-box {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 20px;
        border-radius: 15px;
        margin: 20px 0;
        box-shadow: 0 5px 20px rgba(240, 147, 251, 0.3);
        animation: pulse 2s ease-in-out infinite;
    }

    @keyframes pulse {
        0%, 100% { transform: scale(1); }
        50% { transform: scale(1.02); }
    }

    /* Emoji icons */
    .emoji-icon {
        font-size: 2rem;
        margin-right: 10px;
        animation: rotate 2s ease-in-out infinite;
    }

    @keyframes rotate {
        0%, 100% { transform: rotate(0deg); }
        50% { transform: rotate(10deg); }
    }

    /* Stats container */
    .stats-container {
        display: flex;
        justify-content: space-around;
        margin: 20px 0;
    }

    .stat-box {
        background: white;
        border-radius: 15px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 5px 20px rgba(0, 0, 0, 0.1);
        transition: all 0.3s ease;
    }

    .stat-box:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 30px rgba(0, 0, 0, 0.15);
    }

    /* Progress bar animation */
    @keyframes progress {
        0% { width: 0%; }
        100% { width: 100%; }
    }

    .progress-bar {
        height: 4px;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        animation: progress 2s ease-in-out;
        border-radius: 2px;
    }

    /* Glassmorphism effect */
    .glass-card {
        background: rgba(255, 255, 255, 0.25);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        border: 1px solid rgba(255, 255, 255, 0.18);
        padding: 30px;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'history' not in st.session_state:
    st.session_state.history = []
if 'response_count' not in st.session_state:
    st.session_state.response_count = 0

# Main title with animation
st.markdown('<h1 class="main-title">🎥 YouTube ChatMate</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">✨ Your AI-powered YouTube video assistant ✨</p>', unsafe_allow_html=True)

# Sidebar for history
with st.sidebar:
    st.markdown("### 📜 Chat History")
    st.markdown("---")

    if len(st.session_state.history) == 0:
        st.info("💭 No history yet. Start chatting!")
    else:
        for idx, item in enumerate(reversed(st.session_state.history[-5:])):  # Show last 5
            with st.expander(f"🔍 Query {len(st.session_state.history) - idx}", expanded=False):
                st.markdown(f"**Question:** {item['query']}")
                st.markdown(f"**Response:** {item['response'][:100]}...")
                st.caption(f"🕒 {item['timestamp']}")

    st.markdown("---")
    st.markdown(f"### 📊 Stats")
    st.metric("Total Queries", len(st.session_state.history))

    if st.button("🗑️ Clear History"):
        st.session_state.history = []
        st.rerun()

# Main content area
col1, col2 = st.columns([3, 1])

with col1:
    # Video URL input with icon
    st.markdown("### 🔗 Step 1: Enter YouTube Video URL")
    video_url = st.text_input(
        "Video URL",
        placeholder="https://www.youtube.com/watch?v=...",
        label_visibility="collapsed"
    )

with col2:
    st.markdown("### ")
    st.markdown("### ")
    if video_url:
        st.success("✅ URL Ready!")
    else:
        st.warning("⏳ Waiting...")

# Query input section
if video_url:
    st.markdown("### 💬 Step 2: Ask Your Question")

    col1, col2 = st.columns([4, 1])

    with col1:
        query = st.text_input(
            "Your Question",
            placeholder="What is this video about? What are the key points? etc.",
            label_visibility="collapsed"
        )

    with col2:
        st.markdown("###")
        quick_query = st.selectbox(
            "Quick",
            ["Custom", "Summarize", "Key Points", "Main Topic"],
            label_visibility="collapsed"
        )

    # Use quick query if selected
    if quick_query != "Custom":
        if quick_query == "Summarize":
            query = "Provide a comprehensive summary of this video"
        elif quick_query == "Key Points":
            query = "What are the key points discussed in this video?"
        elif quick_query == "Main Topic":
            query = "What is the main topic of this video?"

    if not query:
        query = "Describe this video in detail"

    st.markdown("### ")

    # Action buttons
    col1, col2, col3 = st.columns([2, 2, 1])

    with col1:
        analyze_button = st.button("🚀 Analyze Video")

    with col2:
        new_chat_button = st.button("🔄 New Chat")

    if analyze_button:
        # Progress indicator
        progress_bar = st.progress(0)
        status_text = st.empty()

        try:
            # Step 1: Loading video
            status_text.markdown("### 🎬 Loading video transcript...")
            progress_bar.progress(25)
            time.sleep(0.5)

            db = create_db_from_youtube_video_url(video_url=video_url)

            # Step 2: Processing
            status_text.markdown("### 🧠 Processing with AI...")
            progress_bar.progress(50)
            time.sleep(0.5)

            response, docs = get_response_from_query(db, query)

            # Step 3: Generating response
            status_text.markdown("### ✍️ Generating response...")
            progress_bar.progress(75)
            time.sleep(0.5)

            progress_bar.progress(100)
            status_text.markdown("### ✅ Complete!")
            time.sleep(0.5)

            # Clear progress indicators
            progress_bar.empty()
            status_text.empty()

            # Success animation
            st.balloons()

            # Display response in a beautiful card
            st.markdown("---")
            st.markdown("### 🎯 Response")

            # Create response card with animation
            response_html = f"""
            <div class="response-card">
                <h3 style="color: #667eea; margin-bottom: 20px;">💡 AI Response</h3>
                <p style="font-size: 1.1rem; line-height: 1.8; color: #2d3748;">
                    {response}
                </p>
            </div>
            """
            st.markdown(response_html, unsafe_allow_html=True)

            # Add to history
            from datetime import datetime
            st.session_state.history.append({
                'query': query,
                'response': response,
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            })
            st.session_state.response_count += 1

            # Show related documents
            with st.expander("📚 View Related Transcript Segments"):
                for idx, doc in enumerate(docs, 1):
                    st.markdown(f"**Segment {idx}:**")
                    st.text(doc.page_content[:300] + "...")
                    st.markdown("---")

            # Success message
            st.success(f"🎉 Response generated successfully! Total queries: {st.session_state.response_count}")

        except Exception as e:
            progress_bar.empty()
            status_text.empty()
            st.error(f"❌ Error: {str(e)}")
            st.info("💡 Tip: Make sure the YouTube URL is valid and the video has captions/transcript available.")

    if new_chat_button:
        st.session_state['video_url'] = ""
        st.session_state['query'] = ""
        st.rerun()

else:
    # Show welcome card when no URL is entered
    st.markdown("""
    <div class="info-box">
        <h2 style="margin-top: 0;">👋 Welcome to YouTube ChatMate!</h2>
        <p style="font-size: 1.1rem; line-height: 1.8;">
            🎯 <b>How it works:</b><br>
            1️⃣ Paste a YouTube video URL<br>
            2️⃣ Ask any question about the video<br>
            3️⃣ Get AI-powered answers instantly!<br><br>
            💡 <b>Try asking:</b><br>
            • "What is the main topic?"<br>
            • "Summarize the key points"<br>
            • "What are the conclusions?"<br>
            • Or any custom question!
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Feature highlights
    st.markdown("### ✨ Features")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="stat-box">
            <div style="font-size: 3rem;">🤖</div>
            <h3>AI-Powered</h3>
            <p>Advanced GPT-3.5 technology</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="stat-box">
            <div style="font-size: 3rem;">⚡</div>
            <h3>Fast & Accurate</h3>
            <p>Quick responses with high accuracy</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="stat-box">
            <div style="font-size: 3rem;">📝</div>
            <h3>Smart Analysis</h3>
            <p>Deep understanding of content</p>
        </div>
        """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #888; padding: 20px;">
    <p>Made with ❤️ using Streamlit and OpenAI | © 2025 YouTube ChatMate</p>
</div>
""", unsafe_allow_html=True)
