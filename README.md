# 🎥 YouTube ChatMate

YouTube ChatMate is an AI-powered tool that provides instant insights from YouTube videos. It uses advanced GPT-3.5 technology to extract key information and provide concise summaries and details, making video analysis quick and efficient with a beautiful, modern interface.

## ✨ Features

### Core Features
- **🤖 AI-Powered Analysis**: Leverages OpenAI's GPT-3.5-turbo for intelligent video analysis
- **⚡ Instant Insights**: Simply input the YouTube video URL and get concise summaries and details in seconds
- **📝 Smart Q&A**: Ask any question about the video and get accurate answers based on the transcript
- **📚 Transcript Analysis**: Uses FAISS vector database for efficient similarity search
- **📊 Query History**: Track your previous queries with timestamps in the sidebar
- **💾 Session State**: Maintains conversation history throughout your session

### UI/UX Enhancements
- **🎨 Modern Design**: Beautiful gradient-based color scheme with professional aesthetics
- **✨ Smooth Animations**: Engaging animations including:
  - Fade-in effects for page load
  - Slide-down animations for titles
  - Slide-up animations for responses
  - Hover effects on buttons and cards
  - Progress animations
  - Success balloon animations
- **🎯 Intuitive Layout**: Wide-screen layout with organized sections
- **🌈 Custom Styling**:
  - Gradient backgrounds and buttons
  - Rounded corners and shadows
  - Custom Google Fonts (Poppins)
  - Responsive design elements
- **📱 Visual Feedback**:
  - Real-time progress indicators
  - Status updates during processing
  - Success/error messages with icons
  - Loading states
- **🎪 Interactive Elements**:
  - Quick query templates (Summarize, Key Points, Main Topic)
  - Expandable transcript segments
  - Collapsible history in sidebar
  - Clear history button
  - Stats dashboard

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- OpenAI API key

### Setup Steps

#### 1. Clone the repository
```bash
git clone https://github.com/KushanManahara/Youtube-ChatMate
cd Youtube-ChatMate
```

#### 2. Install dependencies
```bash
pip install -r requirements.txt
```

#### 3. Set up environment variables
Create a `.env` file in the project root and add your OpenAI API key:
```bash
OPENAI_API_KEY=your_api_key_here
```

## 💻 Usage

### Running the Application

#### 1. Start the Streamlit app
```bash
streamlit run ui.py
```

#### 2. Using the Interface

**Step 1: Enter YouTube URL**
- Paste any YouTube video URL into the input field
- The video must have captions/transcript available
- You'll see a ✅ indicator when the URL is ready

**Step 2: Ask Your Question**
- Type your custom question, or
- Select a quick query template:
  - **Summarize**: Get a comprehensive summary
  - **Key Points**: Extract main points
  - **Main Topic**: Understand the main theme

**Step 3: Analyze**
- Click "🚀 Analyze Video" to process
- Watch the progress indicators:
  - 🎬 Loading transcript
  - 🧠 Processing with AI
  - ✍️ Generating response
- Enjoy the balloon animation on success! 🎉

**Features in Action:**
- View AI-generated responses in beautiful gradient cards
- Expand to see related transcript segments
- Check your query history in the sidebar
- Clear history anytime with the 🗑️ button
- Start a new chat with the 🔄 button

## 🎨 UI Highlights

The new interface features:
- **Gradient Color Scheme**: Purple/violet gradients (#667eea → #764ba2)
- **Modern Typography**: Poppins font family
- **Smooth Transitions**: All elements feature smooth CSS animations
- **Responsive Layout**: Wide-screen optimized with flexible columns
- **Interactive Elements**: Hover effects, loading states, and success animations
- **Visual Hierarchy**: Clear step-by-step flow with organized sections

## 🛠️ Technology Stack

- **Frontend**: Streamlit with custom CSS
- **LLM**: OpenAI GPT-3.5-turbo
- **Framework**: LangChain for LLM orchestration
- **Vector Database**: FAISS (Facebook AI Similarity Search)
- **Embeddings**: OpenAI Embeddings
- **Data Source**: YouTube Transcript API
- **Text Processing**: RecursiveCharacterTextSplitter
- **Styling**: Custom CSS with animations and gradients

## 📝 What's New in the Enhanced Version

### UI/UX Improvements
✅ Modern gradient-based design system
✅ Smooth CSS animations throughout the app
✅ Progress indicators for better user feedback
✅ Quick query templates for common questions
✅ Session state management for history tracking
✅ Responsive wide-screen layout
✅ Custom fonts and typography
✅ Beautiful card-based response display
✅ Interactive sidebar with collapsible history
✅ Success animations (balloons!)
✅ Error handling with helpful messages
✅ Stats dashboard
✅ Loading states and transitions

### Functional Improvements
✅ Query history with timestamps
✅ Expandable transcript segments
✅ Clear history functionality
✅ Quick query presets
✅ Better error messages
✅ Real-time status updates during processing

## 🎯 Authors

- [@KushanManahara](https://github.com/KushanManahara)
- [@dhananjayawmt](https://github.com/dhananjayawmt)
