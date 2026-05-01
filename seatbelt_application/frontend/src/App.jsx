import React, { useState } from 'react';
import WebcamCapture from './components/WebcamCapture';
import ImageUpload from './components/ImageUpload';
import './App.css';

function App() {
  const [activeTab, setActiveTab] = useState('webcam');

  return (
    <div className="App">
      {/* Navigation Bar */}
      <nav className="navbar">
        <div className="nav-container">
          <div className="nav-logo">
            <span className="logo-icon">🛡️</span>
            <h1 style={{color: "green"}}>DETECT SEATBELT</h1>
            
          </div>
          <div className="nav-buttons">
            <button
              className={`nav-button ${activeTab === 'webcam' ? 'active' : ''}`}
              onClick={() => setActiveTab('webcam')}
            >
              📹 Webcam
            </button>
            <button
              className={`nav-button ${activeTab === 'upload' ? 'active' : ''}`}
              onClick={() => setActiveTab('upload')}
            >
              📤 Upload
            </button>
          </div>
        </div>
      </nav>

      {/* Main Content */}
      <main className="main-content">
        {activeTab === 'webcam' && <WebcamCapture />}
        {activeTab === 'upload' && <ImageUpload />}
      </main>

      {/* Footer */}
      <footer className="footer">
        <div className="footer-container">
          <p>🚗 Seatbelt Detection System | Real-time AI-powered Safety Detection</p>
          <p className="footer-subtitle">Built with React, Flask, and PyTorch</p>
        </div>
      </footer>
    </div>
  );
}

export default App;