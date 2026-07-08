// PRISM - Enhanced JavaScript with Image Upload & URL Scanning

/* ============================================================
   PRISM AUTH MODULE
   Handles sign-up, login, session persistence, and logout.
   Uses localStorage – all data stays in the browser only.
   ============================================================ */

(function initPrismAuth() {
    // ── Storage keys ──────────────────────────────────────────
    const USERS_KEY   = 'prism_users';
    const SESSION_KEY = 'prism_session';

    // ── Predefined Admins ─────────────────────────────────────
    const PREDEFINED_ADMINS = {
        'admin': 'admin123'
    };

    // ── Auth mode state ──────────────────────────────────────
    let isLoginMode = true;
    let authRole = 'user'; // Tracks active portal mode
    window.authRole = authRole; // Expose globally for other functions (e.g. displayC2PaResults)

    // ── Helpers ───────────────────────────────────────────────
    function getUsers() {
        try { return JSON.parse(localStorage.getItem(USERS_KEY) || '{}'); }
        catch(e) { return {}; }
    }

    function saveUsers(users) {
        localStorage.setItem(USERS_KEY, JSON.stringify(users));
    }

    function getSession() {
        try { return JSON.parse(localStorage.getItem(SESSION_KEY) || 'null'); }
        catch(e) { return null; }
    }

    function saveSession(username, role) {
        localStorage.setItem(SESSION_KEY, JSON.stringify({ username, role, ts: Date.now() }));
    }

    function clearSession() {
        localStorage.removeItem(SESSION_KEY);
    }

    function getUserObject(username) {
        if (PREDEFINED_ADMINS[username]) {
            return {
                password: btoa(PREDEFINED_ADMINS[username]),
                role: 'admin'
            };
        }
        const users = getUsers();
        const userObj = users[username];
        if (!userObj) return null;
        // Backwards compatibility: Wrap simple password string into object
        if (typeof userObj === 'string') {
            return { password: userObj, role: 'user' };
        }
        return userObj;
    }

    function shakeCard() {
        const card = document.getElementById('authCard');
        if (!card) return;
        card.classList.remove('auth-shake');
        void card.offsetWidth; // reflow to restart animation
        card.classList.add('auth-shake');
        card.addEventListener('animationend', () => card.classList.remove('auth-shake'), { once: true });
    }

    function setAuthError(msg) {
        let err = document.getElementById('authError');
        if (!err) {
            err = document.createElement('div');
            err.id = 'authError';
            err.style.cssText = 'color:#ef4444;font-size:.875rem;margin-bottom:.75rem;padding:.6rem 1rem;background:rgba(239,68,68,0.1);border-radius:10px;border:1px solid rgba(239,68,68,0.25);text-align:left;';
            const btn = document.getElementById('authBtn');
            if (btn) btn.parentNode.insertBefore(err, btn);
        }
        err.textContent = msg;
        err.style.display = 'block';
        shakeCard();
    }

    function clearAuthError() {
        const err = document.getElementById('authError');
        if (err) err.style.display = 'none';
    }

    // ── Role portal selection ─────────────────────────────────
    window.setAuthRole = function(role) {
        authRole = role;
        window.authRole = role; // keep global in sync
        const roleInput = document.getElementById('authRole');
        if (roleInput) roleInput.value = role;

        const roleUserBtn = document.getElementById('roleUserBtn');
        const roleAdminBtn = document.getElementById('roleAdminBtn');
        const authCard = document.getElementById('authCard');

        if (role === 'admin') {
            if (roleUserBtn) roleUserBtn.classList.remove('active');
            if (roleAdminBtn) roleAdminBtn.classList.add('active');
            if (authCard) authCard.classList.add('admin-mode');
        } else {
            if (roleUserBtn) roleUserBtn.classList.add('active');
            if (roleAdminBtn) roleAdminBtn.classList.remove('active');
            if (authCard) authCard.classList.remove('admin-mode');
        }
    };

    // ── Constraints & Overlays ────────────────────────────────
    function applyPortalConstraints() {
        const roleSelector = document.querySelector('.auth-role-selector');
        const authFooterText = document.querySelector('.auth-footer-text');
        
        if (roleSelector) {
            roleSelector.style.display = isLoginMode ? 'flex' : 'none';
        }
        if (authFooterText) {
            authFooterText.style.display = 'block';
        }
        if (!isLoginMode) {
            // Force user role in sign-up mode
            window.setAuthRole('user');
        }
    }

    function updateAuthModeUI() {
        const title       = document.getElementById('authTitle');
        const subtitle    = document.getElementById('authSubtitle');
        const btnSpan     = document.querySelector('#authBtn span');
        const togglePrompt = document.getElementById('authTogglePrompt');
        const toggleLink  = document.getElementById('authToggleLink');
        const confirmGrp  = document.getElementById('confirmPasswordGroup');
        const confirmInput = document.getElementById('authConfirmPassword');

        if (isLoginMode) {
            if (title)        title.textContent = 'Secure Sign In';
            if (subtitle)     subtitle.textContent = 'Welcome back! Access your privacy-first real-time scam scanner.';
            if (btnSpan)      btnSpan.textContent = 'Log In';
            if (togglePrompt) togglePrompt.textContent = "Don't have an account?";
            if (toggleLink)   toggleLink.textContent = 'Sign Up';
            if (confirmGrp)   confirmGrp.style.display = 'none';
            if (confirmInput) confirmInput.required = false;
        } else {
            if (title)        title.textContent = 'Create Account';
            if (subtitle)     subtitle.textContent = 'Join PRISM – your personal AI-powered shield against scams.';
            if (btnSpan)      btnSpan.textContent = 'Sign Up';
            if (togglePrompt) togglePrompt.textContent = 'Already have an account?';
            if (toggleLink)   toggleLink.textContent = 'Log In';
            if (confirmGrp)   confirmGrp.style.display = 'block';
            if (confirmInput) confirmInput.required = true;
        }
    }

    function showAccessDeniedOverlay() {
        // Hide standard containers
        const authPage = document.getElementById('authPage');
        const mainApp  = document.getElementById('mainApp');
        if (authPage) authPage.style.display = 'none';
        if (mainApp)  mainApp.style.display = 'none';

        // Check if overlay already exists
        let overlay = document.getElementById('accessDeniedOverlay');
        if (!overlay) {
            overlay = document.createElement('div');
            overlay.id = 'accessDeniedOverlay';
            overlay.className = 'access-denied-overlay';
            document.body.appendChild(overlay);
        }

        let secondsRemaining = 3;
        
        overlay.innerHTML = `
            <div class="access-denied-card glass-card">
                <div class="denied-icon-wrapper">
                    <i class="bi bi-shield-lock-fill denied-icon"></i>
                </div>
                <h1 class="h3 fw-bold mb-3 text-gradient">Access Denied</h1>
                <p class="text-custom-subtle mb-4">
                    This portal is restricted to authorized administrators only. 
                    Non-admin accounts are blocked from accessing live telemetry and model controls.
                </p>
                <div class="denied-timer">
                    <div class="spinner-border spinner-border-sm text-primary me-2" role="status"></div>
                    Redirecting to home in <span id="countdownSecs">${secondsRemaining}</span>s...
                </div>
            </div>
        `;
        overlay.style.display = 'flex';

        const interval = setInterval(() => {
            secondsRemaining--;
            const countdownEl = document.getElementById('countdownSecs');
            if (countdownEl) {
                countdownEl.textContent = secondsRemaining;
            }
            if (secondsRemaining <= 0) {
                clearInterval(interval);
                window.location.href = '/';
            }
        }, 1000);
    }

    // ── Reveal / hide main app ────────────────────────────────
    function showApp(username, role = 'user') {
        const isDashboard = window.location.pathname.includes('/dashboard');
        if (isDashboard && role !== 'admin') {
            showAccessDeniedOverlay();
            return;
        }

        const authPage = document.getElementById('authPage');
        const mainApp  = document.getElementById('mainApp');
        if (authPage) authPage.style.display = 'none';
        if (mainApp)  {
            mainApp.style.display = 'block';
            mainApp.style.animation = 'fadeInApp .45s ease forwards';
        }

        // Populate navbar user info & badges
        const navUserInfo     = document.getElementById('navUserInfo');
        const navUsernameText  = document.getElementById('navUsernameText');
        const navUserBadge     = document.getElementById('navUserBadge');
        if (navUserInfo)     navUserInfo.style.setProperty('display', 'flex', 'important');
        if (navUsernameText)  navUsernameText.textContent = username;
        if (navUserBadge) {
            navUserBadge.textContent = role;
            navUserBadge.className = 'badge-role ' + (role === 'admin' ? 'role-admin' : 'role-user');
        }

        // Conditionally toggle admin-only panel
        const trainTabItem = document.getElementById('train-tab-item');
        if (trainTabItem) {
            if (role === 'admin') {
                trainTabItem.style.display = 'block';
            } else {
                trainTabItem.style.display = 'none';
                // If train tab was selected, click back to text scanner
                const trainTab = document.getElementById('train-tab');
                if (trainTab && trainTab.classList.contains('active')) {
                    const textTab = document.getElementById('text-tab');
                    if (textTab) textTab.click();
                }
            }
        }
    }

    function showAuth() {
        const authPage = document.getElementById('authPage');
        const mainApp  = document.getElementById('mainApp');
        if (authPage) authPage.style.display = 'flex';
        if (mainApp)  mainApp.style.display = 'none';

        // Hide navbar user info
        const navUserInfo = document.getElementById('navUserInfo');
        if (navUserInfo)  navUserInfo.style.setProperty('display', 'none', 'important');

        applyPortalConstraints();
    }

    // ── Toggle login ↔ signup ─────────────────────────────────
    window.toggleAuthMode = function() {
        isLoginMode = !isLoginMode;
        clearAuthError();
        updateAuthModeUI();
        applyPortalConstraints();
    };

    // ── Password visibility toggle ────────────────────────────
    window.togglePasswordVisibility = function(inputId, iconId) {
        const input = document.getElementById(inputId);
        const icon  = document.getElementById(iconId);
        if (!input || !icon) return;
        if (input.type === 'password') {
            input.type = 'text';
            icon.classList.replace('bi-eye', 'bi-eye-slash');
        } else {
            input.type = 'password';
            icon.classList.replace('bi-eye-slash', 'bi-eye');
        }
    };

    // ── Handle form submit ────────────────────────────────────
    window.handleAuthSubmit = function() {
        clearAuthError();
        const username = (document.getElementById('authUsername')?.value || '').trim();
        const password = (document.getElementById('authPassword')?.value || '');
        const confirm  = (document.getElementById('authConfirmPassword')?.value || '');

        if (!username) { setAuthError('Username cannot be empty.'); return; }
        if (username.length < 3) { setAuthError('Username must be at least 3 characters.'); return; }
        if (!password) { setAuthError('Password cannot be empty.'); return; }

        const users = getUsers();

        if (isLoginMode) {
            // ── LOGIN ──
            const userObj = getUserObject(username);
            if (!userObj) {
                setAuthError('No account found. Sign up first!');
                return;
            }
            if (userObj.password !== btoa(password)) {
                setAuthError('Incorrect password. Please try again.');
                return;
            }
            
            // Check portal/role match
            const targetRole = authRole;
            if (userObj.role !== targetRole) {
                setAuthError(`Role mismatch: This account is registered as a ${userObj.role.toUpperCase()}. Please use the correct Portal.`);
                return;
            }

            saveSession(username, targetRole);
            animateAndShow(username, targetRole);

        } else {
            // ── REGISTER ──
            if (authRole === 'admin') {
                setAuthError('Administrator registration is disabled. Only pre-configured admin accounts can log in.');
                return;
            }
            if (PREDEFINED_ADMINS[username] || username.toLowerCase() === 'admin') {
                setAuthError('This username is reserved for system administrators.');
                return;
            }
            if (password.length < 6) { setAuthError('Password must be at least 6 characters.'); return; }
            if (password !== confirm)  { setAuthError('Passwords do not match.'); return; }
            if (users[username])       { setAuthError('Username already taken. Try another.'); return; }

            users[username] = {
                password: btoa(password),
                role: authRole
            };
            saveUsers(users);
            saveSession(username, authRole);
            animateAndShow(username, authRole);
        }
    };

    function animateAndShow(username, role) {
        const btn = document.getElementById('authBtn');
        if (btn) {
            btn.innerHTML = '<i class="bi bi-check-circle-fill"></i> Success!';
            btn.style.background = 'linear-gradient(135deg, #10b981 0%, #059669 100%)';
        }
        setTimeout(() => showApp(username, role), 450);
    }

    // ── Logout ────────────────────────────────────────────────
    window.handleLogout = function() {
        clearSession();
        showAuth();
        // Reset form and role state
        isLoginMode = true;
        window.setAuthRole('user');
        const form = document.getElementById('authForm');
        if (form) form.reset();
        // Reset toggle prompt
        const togglePrompt = document.getElementById('authTogglePrompt');
        const toggleLink   = document.getElementById('authToggleLink');
        const confirmGrp   = document.getElementById('confirmPasswordGroup');
        const title        = document.getElementById('authTitle');
        const subtitle     = document.getElementById('authSubtitle');
        const btnSpan      = document.querySelector('#authBtn span');
        if (title)        title.textContent = 'Secure Sign In';
        if (subtitle)     subtitle.textContent = 'Welcome to PRISM. Access your privacy-first real-time scam scanner.';
        if (btnSpan)      btnSpan.textContent = 'Log In';
        if (togglePrompt) togglePrompt.textContent = "Don't have an account?";
        if (toggleLink)   toggleLink.textContent = 'Sign Up';
        if (confirmGrp)   confirmGrp.style.display = 'none';
        // Reset button style
        const btn = document.getElementById('authBtn');
        if (btn) {
            btn.innerHTML = '<span>Log In</span> <i class="bi bi-arrow-right-short"></i>';
            btn.style.background = '';
        }
    };

    // ── Add fadeInApp keyframe dynamically ────────────────────
    (function addFadeKeyframe() {
        if (document.getElementById('prism-auth-style')) return;
        const style = document.createElement('style');
        style.id = 'prism-auth-style';
        style.textContent = `
            @keyframes fadeInApp {
                from { opacity: 0; transform: translateY(12px); }
                to   { opacity: 1; transform: translateY(0); }
            }
        `;
        document.head.appendChild(style);
    })();

    // ── Boot: check existing session on page load ─────────────
    document.addEventListener('DOMContentLoaded', function() {
        applyPortalConstraints();
        const session = getSession();
        if (session && session.username) {
            // Sync authRole from the persisted session for downstream checks
            authRole = session.role || 'user';
            window.authRole = authRole;
            showApp(session.username, session.role || 'user');
        } else {
            showAuth();
        }
    });

})(); // end PRISM Auth Module

document.addEventListener('DOMContentLoaded', function () {
    // Elements
    const textAnalyzeForm = document.getElementById('analyzeForm');
    const imageForm = document.getElementById('imageForm');
    const messageInput = document.getElementById('messageInput');
    const imageInput = document.getElementById('imageInput');
    const imageUploadArea = document.getElementById('imageUploadArea');
    const imagePreview = document.getElementById('imagePreview');
    const uploadPlaceholder = document.getElementById('uploadPlaceholder');
    const analyzeImageBtn = document.getElementById('analyzeImageBtn');
    const loadingSpinner = document.getElementById('loadingSpinner');
    const resultsContainer = document.getElementById('resultsContainer');

    // Deepfake elements
    const deepfakeForm = document.getElementById('deepfakeForm');
    const deepfakeInput = document.getElementById('deepfakeInput');
    const deepfakeUploadArea = document.getElementById('deepfakeUploadArea');
    const deepfakePreview = document.getElementById('deepfakePreview');
    const deepfakeVideoPreview = document.getElementById('deepfakeVideoPreview');
    const deepfakePlaceholder = document.getElementById('deepfakePlaceholder');
    const analyzeDeepfakeBtn = document.getElementById('analyzeDeepfakeBtn');

    // Train Deepfake elements
    const trainDeepfakeForm = document.getElementById('trainDeepfakeForm');
    const trainDeepfakeInput = document.getElementById('trainDeepfakeInput');
    const trainDeepfakeUploadArea = document.getElementById('trainDeepfakeUploadArea');
    const trainDeepfakePreview = document.getElementById('trainDeepfakePreview');
    const trainDeepfakePlaceholder = document.getElementById('trainDeepfakePlaceholder');
    const getTrainScoreBtn = document.getElementById('getTrainScoreBtn');
    const trainFeedbackSection = document.getElementById('trainFeedbackSection');
    const trainScoreValue = document.getElementById('trainScoreValue');
    const trainScoreDetails = document.getElementById('trainScoreDetails');
    const feedbackRealBtn = document.getElementById('feedbackRealBtn');
    const feedbackAiBtn = document.getElementById('feedbackAiBtn');
    const feedbackDeepfakeBtn = document.getElementById('feedbackDeepfakeBtn');
    const trainSuccessMsg = document.getElementById('trainSuccessMsg');

    let selectedImage = null;
    let selectedDeepfakeMedia = null;
    let selectedTrainImage = null;
    let trainImageQueue = [];
    let currentTrainImageIndex = 0;
    
    // Initial placement of results container
    if (resultsContainer && textAnalyzeForm) {
        textAnalyzeForm.parentNode.appendChild(resultsContainer);
    }

    const trainingLoader = document.getElementById('trainingLoader');
    const trainImageCounter = document.getElementById('trainImageCounter');

    // Global drag and drop prevention
    ['dragover', 'drop'].forEach(eventName => {
        document.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
        }, false);
    });

    // Image upload area click
    if (imageUploadArea) {
        imageUploadArea.addEventListener('click', () => {
            imageInput.click();
        });

        // Drag and drop handlers
        ['dragenter', 'dragover'].forEach(eventName => {
            imageUploadArea.addEventListener(eventName, (e) => {
                e.preventDefault();
                e.stopPropagation();
                imageUploadArea.classList.add('dragover');
            });
        });

        imageUploadArea.addEventListener('dragleave', (e) => {
            e.preventDefault();
            imageUploadArea.classList.remove('dragover');
        });

        imageUploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            imageUploadArea.classList.remove('dragover');

            const files = e.dataTransfer.files;
            if (files.length > 0) {
                handleImageFile(files[0]);
            }
        });
    }

    // Image input change
    if (imageInput) {
        imageInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                handleImageFile(e.target.files[0]);
            }
        });
    }

    function handleImageFile(file) {
        // Validate file type
        if (!file.type.startsWith('image/')) {
            alert('Please select a valid image file');
            return;
        }

        // Validate file size (16MB)
        if (file.size > 16 * 1024 * 1024) {
            alert('File size must be less than 16MB');
            return;
        }

        selectedImage = file;

        // Show preview
        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            imagePreview.style.display = 'block';
            uploadPlaceholder.style.display = 'none';
            analyzeImageBtn.disabled = false;
        };
        reader.readAsDataURL(file);
    }

    // Deepfake upload area handlers
    if (deepfakeUploadArea) {
        deepfakeUploadArea.addEventListener('click', () => {
            deepfakeInput.click();
        });

        ['dragenter', 'dragover'].forEach(eventName => {
            deepfakeUploadArea.addEventListener(eventName, (e) => {
                e.preventDefault();
                e.stopPropagation();
                deepfakeUploadArea.classList.add('dragover');
            });
        });

        deepfakeUploadArea.addEventListener('dragleave', (e) => {
            e.preventDefault();
            deepfakeUploadArea.classList.remove('dragover');
        });

        deepfakeUploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            deepfakeUploadArea.classList.remove('dragover');
            if (e.dataTransfer.files.length > 0) {
                handleDeepfakeFile(e.dataTransfer.files[0]);
            }
        });
    }

    if (deepfakeInput) {
        deepfakeInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                handleDeepfakeFile(e.target.files[0]);
            }
        });
    }

    function handleDeepfakeFile(file) {
        const isImage = file.type.startsWith('image/');
        const isVideo = file.type.startsWith('video/');
        if (!isImage && !isVideo) {
            alert('Please select a valid image or video file');
            return;
        }

        if (file.size > 50 * 1024 * 1024) {
            alert('File size must be less than 50MB');
            return;
        }

        selectedDeepfakeMedia = file;
        const reader = new FileReader();
        
        reader.onload = (e) => {
            deepfakePlaceholder.style.display = 'none';
            if (isImage) {
                deepfakePreview.src = e.target.result;
                deepfakePreview.style.display = 'block';
                deepfakeVideoPreview.style.display = 'none';
                deepfakeVideoPreview.src = "";
            } else {
                deepfakeVideoPreview.src = e.target.result;
                deepfakeVideoPreview.style.display = 'block';
                deepfakePreview.style.display = 'none';
                deepfakePreview.src = "";
            }
            analyzeDeepfakeBtn.disabled = false;
        };
        reader.readAsDataURL(file);
    }

    // Train Deepfake upload area handlers
    if (trainDeepfakeUploadArea) {
        trainDeepfakeUploadArea.addEventListener('click', () => {
            trainDeepfakeInput.click();
        });

        ['dragenter', 'dragover'].forEach(eventName => {
            trainDeepfakeUploadArea.addEventListener(eventName, (e) => {
                e.preventDefault();
                e.stopPropagation();
                trainDeepfakeUploadArea.classList.add('dragover');
            });
        });

        trainDeepfakeUploadArea.addEventListener('dragleave', (e) => {
            e.preventDefault();
            trainDeepfakeUploadArea.classList.remove('dragover');
        });

        trainDeepfakeUploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            trainDeepfakeUploadArea.classList.remove('dragover');
            if (e.dataTransfer.files.length > 0) {
                handleTrainFiles(e.dataTransfer.files);
            }
        });
    }

    if (trainDeepfakeInput) {
        trainDeepfakeInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                handleTrainFiles(e.target.files);
            }
        });
    }

    function handleTrainFiles(files) {
        const validFiles = Array.from(files).filter(f => f.type.startsWith('image/'));
        if (validFiles.length === 0) {
            alert('Please select valid image files');
            return;
        }

        trainImageQueue = validFiles;
        currentTrainImageIndex = 0;
        showTrainImage(trainImageQueue[currentTrainImageIndex]);
    }

    // Tab switching logic: Move results container to the active tab panel
    const tabs = document.querySelectorAll('button[data-bs-toggle="pill"]');
    tabs.forEach(tab => {
        tab.addEventListener('shown.bs.tab', (e) => {
            const targetId = e.target.id;
            const targetPanelId = e.target.getAttribute('data-bs-target');
            const targetPanel = document.querySelector(targetPanelId);
            
            if (targetPanel && resultsContainer) {
                // Move the results container inside the active tab panel
                targetPanel.appendChild(resultsContainer);
                // Hide results container when switching to clear old results
                resultsContainer.style.display = 'none';
            }
        });
    });

    function showTrainImage(file) {
        selectedTrainImage = file;
        const reader = new FileReader();
        
        reader.onload = (e) => {
            trainDeepfakePlaceholder.style.display = 'none';
            trainDeepfakePreview.src = e.target.result;
            trainDeepfakePreview.style.display = 'block';
            getTrainScoreBtn.disabled = false;
            
            if (trainImageCounter) {
                if (trainImageQueue.length > 1) {
                    trainImageCounter.style.display = 'inline-block';
                    trainImageCounter.textContent = `Image ${currentTrainImageIndex + 1} of ${trainImageQueue.length}`;
                } else {
                    trainImageCounter.style.display = 'none';
                }
            }
            
            // Reset feedback section
            trainFeedbackSection.style.display = 'none';
            trainSuccessMsg.style.display = 'none';
        };
        reader.readAsDataURL(file);
    }

    // Text form submission
    if (textAnalyzeForm) {
        textAnalyzeForm.addEventListener('submit', async function (e) {
            e.preventDefault();

            const message = messageInput.value.trim();

            if (!message) {
                alert('Please enter a message to analyze');
                return;
            }

            await analyzeText(message);
        });
    }

    // Image form submission
    if (imageForm) {
        imageForm.addEventListener('submit', async function (e) {
            e.preventDefault();

            if (!selectedImage) {
                alert('Please select an image first');
                return;
            }

            await analyzeImage(selectedImage);
        });
    }

    // Deepfake form submission
    if (deepfakeForm) {
        deepfakeForm.addEventListener('submit', async function (e) {
            e.preventDefault();
            if (!selectedDeepfakeMedia) {
                alert('Please select an image or video first');
                return;
            }
            await analyzeDeepfake(selectedDeepfakeMedia);
        });
    }

    // Train Deepfake form submission
    if (trainDeepfakeForm) {
        trainDeepfakeForm.addEventListener('submit', async function (e) {
            e.preventDefault();
            if (!selectedTrainImage) {
                alert('Please select an image first');
                return;
            }
            await getTrainScore(selectedTrainImage);
        });
    }

    if (feedbackRealBtn) {
        feedbackRealBtn.addEventListener('click', () => submitTrainFeedback('real'));
    }
    if (feedbackAiBtn) {
        feedbackAiBtn.addEventListener('click', () => submitTrainFeedback('ai'));
    }
    if (feedbackDeepfakeBtn) {
        feedbackDeepfakeBtn.addEventListener('click', () => submitTrainFeedback('deepfake'));
    }


    async function getTrainScore(mediaFile) {
        loadingSpinner.style.display = 'block';
        trainFeedbackSection.style.display = 'none';

        try {
            const formData = new FormData();
            formData.append('media', mediaFile);

            const response = await fetch('/analyze-deepfake', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || 'Analysis failed');
            }

            // Show score
            let riskScore = 0;
            if (data.confidence && data.confidence.score !== undefined) {
                riskScore = Math.min(Math.max(data.confidence.score, 0), 100);
            } else if (data.confidence && data.confidence.ai_score !== undefined) {
                riskScore = Math.min(Math.max(data.confidence.ai_score, 0), 100);
            }
            
            trainScoreValue.textContent = riskScore + '%';
            
            if (data.confidence && data.confidence.ai_score !== undefined && data.confidence.face_score !== undefined) {
                 trainScoreDetails.innerHTML = `Breakdown: Face Manipulation = ${data.confidence.face_score}%, AI Artifacts = ${data.confidence.ai_score}%`;
            } else {
                 trainScoreDetails.innerHTML = "";
            }
            
            if (riskScore >= 70) {
                 trainScoreValue.className = "display-4 fw-bold text-danger mb-1";
            } else if (riskScore >= 40) {
                 trainScoreValue.className = "display-4 fw-bold text-warning mb-1";
            } else {
                 trainScoreValue.className = "display-4 fw-bold text-success mb-1";
            }

            trainFeedbackSection.style.display = 'block';
            
            // Also show the full analysis results for consistency as requested
            displayDeepfakeResults(data);
            
            playPingSound();

        } catch (error) {
            alert('Error: ' + error.message);
        } finally {
            loadingSpinner.style.display = 'none';
        }
    }

    async function submitTrainFeedback(label) {
        if (!selectedTrainImage) return;
        
        try {
            const formData = new FormData();
            formData.append('image', selectedTrainImage);
            formData.append('label', label);
            
            feedbackRealBtn.disabled = true;
            feedbackAiBtn.disabled = true;
            if (feedbackDeepfakeBtn) feedbackDeepfakeBtn.disabled = true;

            let clickedBtn = null;
            let originalHtml = "";
            if (label === 'real') clickedBtn = feedbackRealBtn;
            else if (label === 'ai') clickedBtn = feedbackAiBtn;
            else if (label === 'deepfake') clickedBtn = feedbackDeepfakeBtn;

            if (clickedBtn) {
                originalHtml = clickedBtn.innerHTML;
                clickedBtn.innerHTML = '<span class="spinner-border spinner-border-sm" role="status" aria-hidden="true"></span> Training...';
            }

            const response = await fetch('/train-deepfake-feedback', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || 'Failed to submit feedback');
            }

            trainSuccessMsg.style.display = 'block';
            
            // Auto train immediately
            if (trainingLoader) trainingLoader.style.display = 'block';
            const trainRes = await fetch('/api/train-now', { method: 'POST' });
            const trainData = await trainRes.json();
            if (trainingLoader) trainingLoader.style.display = 'none';
            if (!trainData.success) {
                alert('❌ Auto-Training error: ' + (trainData.error || 'Training failed'));
            }
            
            // Advance to next image
            currentTrainImageIndex++;
            if (currentTrainImageIndex < trainImageQueue.length) {
                setTimeout(() => {
                    showTrainImage(trainImageQueue[currentTrainImageIndex]);
                    // Auto-click get score to streamline process
                    getTrainScore(trainImageQueue[currentTrainImageIndex]);
                }, 1000);
            } else {
                setTimeout(() => {
                    if (trainImageQueue.length > 1) {
                        alert("Finished processing all images!");
                    }
                    trainImageQueue = [];
                    currentTrainImageIndex = 0;
                    selectedTrainImage = null;
                    if (trainDeepfakeInput) trainDeepfakeInput.value = '';
                    if (getTrainScoreBtn) getTrainScoreBtn.disabled = true;
                    trainDeepfakePreview.style.display = 'none';
                    trainDeepfakePlaceholder.style.display = 'block';
                    trainFeedbackSection.style.display = 'none';
                    if (trainImageCounter) trainImageCounter.style.display = 'none';
                }, 1000);
            }
        } catch (error) {
            alert('Error: ' + error.message);
        } finally {
            if (label === 'real' && feedbackRealBtn) {
                feedbackRealBtn.innerHTML = '<i class="bi bi-person-check me-1"></i> It\'s Real';
            } else if (label === 'ai' && feedbackAiBtn) {
                feedbackAiBtn.innerHTML = '<i class="bi bi-robot me-1"></i> It\'s AI';
            } else if (label === 'deepfake' && feedbackDeepfakeBtn) {
                feedbackDeepfakeBtn.innerHTML = '<i class="bi bi-person-bounding-box me-1"></i> It\'s Deepfake';
            }
            
            feedbackRealBtn.disabled = false;
            feedbackAiBtn.disabled = false;
            if (feedbackDeepfakeBtn) feedbackDeepfakeBtn.disabled = false;
        }
    }

    async function analyzeDeepfake(mediaFile) {
        loadingSpinner.style.display = 'block';
        resultsContainer.style.display = 'none';

        try {
            const formData = new FormData();
            formData.append('media', mediaFile);

            const response = await fetch('/analyze-deepfake', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || 'Deepfake analysis failed');
            }

            displayDeepfakeResults(data);
            playPingSound();
            
            // Add to history
            addLocalHistory("Visual", data.is_deepfake ? "Scam" : "Safe", true);

        } catch (error) {
            alert('Error: ' + error.message);
        } finally {
            loadingSpinner.style.display = 'none';
        }
    }

    async function analyzeText(text) {
        loadingSpinner.style.display = 'block';
        resultsContainer.style.display = 'none';

        try {
            const response = await fetch('/analyze', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ message: text })
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || 'Analysis failed');
            }

            displayResults(data);
            playPingSound();
            if (data && data.prediction) {
                let currentLanguage = data.language;
                if (data.language_code && data.language_code !== 'unknown') {
                    try {
                        const names = new Intl.DisplayNames(['en'], { type: 'language' });
                        const formattedName = names.of(data.language_code);
                        currentLanguage = formattedName.charAt(0).toUpperCase() + formattedName.slice(1);
                    } catch (e) { }
                }
                addLocalHistory(currentLanguage, data.prediction, false);
            }

        } catch (error) {
            alert('Error: ' + error.message);
        } finally {
            loadingSpinner.style.display = 'none';
        }
    }

    async function analyzeImage(imageFile) {
        loadingSpinner.style.display = 'block';
        resultsContainer.style.display = 'none';

        try {
            const formData = new FormData();
            formData.append('image', imageFile);

            const response = await fetch('/analyze-image', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (!response.ok) {
                let errorMsg = data.error || 'Image analysis failed';
                if (data.installation_guide) {
                    errorMsg += '\n\n' + data.installation_guide;
                }
                throw new Error(errorMsg);
            }

            // Show extracted text in a special section
            if (data.extracted_text) {
                showExtractedText(data.extracted_text, data.ocr_metadata);
            }

            displayResults(data);
            playPingSound();
            if (data && data.prediction) {
                let currentLanguage = data.language || 'Various';
                if (data.language_code && data.language_code !== 'unknown') {
                    try {
                        const names = new Intl.DisplayNames(['en'], { type: 'language' });
                        const formattedName = names.of(data.language_code);
                        currentLanguage = formattedName.charAt(0).toUpperCase() + formattedName.slice(1);
                    } catch (e) { }
                }
                addLocalHistory(currentLanguage, data.prediction, true);
            }

        } catch (error) {
            alert('Error: ' + error.message);
        } finally {
            loadingSpinner.style.display = 'none';
        }
    }

    // --- Added Interactive Features ---
    function playPingSound() {
        try {
            const AudioContext = window.AudioContext || window.webkitAudioContext;
            if (!AudioContext) return;
            const audioCtx = new AudioContext();
            const oscillator = audioCtx.createOscillator();
            const gainNode = audioCtx.createGain();
            oscillator.type = 'sine';
            oscillator.frequency.setValueAtTime(800, audioCtx.currentTime);
            oscillator.frequency.exponentialRampToValueAtTime(1200, audioCtx.currentTime + 0.1);
            gainNode.gain.setValueAtTime(0, audioCtx.currentTime);
            gainNode.gain.linearRampToValueAtTime(0.1, audioCtx.currentTime + 0.05);
            gainNode.gain.linearRampToValueAtTime(0, audioCtx.currentTime + 0.3);
            oscillator.connect(gainNode);
            gainNode.connect(audioCtx.destination);
            oscillator.start();
            oscillator.stop(audioCtx.currentTime + 0.3);
        } catch (e) { console.log("Audio not supported"); }
    }

    async function fetchLiveRecentScans() {
        const historyContainer = document.getElementById('localScanHistory');
        if (!historyContainer) return;

        try {
            const response = await fetch('/api/recent-reports?limit=5');
            const reports = await response.json();

            if (!reports || reports.length === 0) {
                historyContainer.innerHTML = '<p class="text-custom-subtle small opacity-75">No recent scans found.</p>';
                return;
            }

            let html = '';
            reports.forEach(report => {
                const isSafe = report.risk_level.toLowerCase() === 'safe';
                let iconClass = isSafe ? 'bi-shield-check text-success' :
                    (report.risk_level.toLowerCase() === 'suspicious' ? 'bi-shield-exclamation text-warning' : 'bi-shield-exclamation text-danger badge-pulse');

                let displayLanguage = report.language || 'Unknown';
                if (report.language_code && report.language_code !== 'unknown') {
                    try {
                        const names = new Intl.DisplayNames(['en'], { type: 'language' });
                        const formattedName = names.of(report.language_code);
                        displayLanguage = formattedName.charAt(0).toUpperCase() + formattedName.slice(1);
                    } catch (e) { }
                }

                const date = new Date(report.timestamp);
                const timeStr = date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
                const typeStr = report.source === 'image' ? '📸' : '📝';

                html += `
                    <div class="list-group-item bg-transparent border rounded p-2 text-custom-subtle small d-flex justify-content-between align-items-center hover-lift mt-2">
                        <span><i class="bi ${iconClass} me-2"></i> ${typeStr} ${displayLanguage} | ${report.risk_level}</span>
                        <span class="opacity-75">${timeStr}</span>
                    </div>
                `;
            });

            historyContainer.innerHTML = html;
        } catch (e) {
            console.error("Failed to fetch live scans:", e);
        }
    }

    if (document.getElementById('localScanHistory')) {
        fetchLiveRecentScans();
        setInterval(fetchLiveRecentScans, 10000);
    }

    function addLocalHistory(language, riskLevel, isImage) {
        // Trigger an immediate live update fetch to pull the newly added scan from the DB
        setTimeout(fetchLiveRecentScans, 500);
    }

    function showExtractedText(text, metadata) {
        // Create or update extracted text section
        let extractedSection = document.getElementById('extractedTextSection');

        if (!extractedSection) {
            extractedSection = document.createElement('div');
            extractedSection.id = 'extractedTextSection';
            extractedSection.className = 'card glass-card mb-4';
            resultsContainer.insertBefore(extractedSection, resultsContainer.firstChild);
        }

        extractedSection.innerHTML = `
            <div class="card-body p-4">
                <h3 class="h5 mb-3">📄 Extracted Text from Image</h3>
                <div class="result-box mb-3">
                    <p class="mb-0" style="white-space: pre-wrap;">${escapeHtml(text)}</p>
                </div>
                ${metadata ? `
                    <div class="small text-custom-subtle">
                        <span class="me-3">📊 Words: ${metadata.words_detected}</span>
                        <span class="me-3">✅ Confidence: ${metadata.average_confidence}%</span>
                        <span>🌐 Languages: ${metadata.languages_checked.slice(0, 3).join(', ')}</span>
                    </div>
                ` : ''}
            </div>
        `;
        extractedSection.style.display = 'block';
    }

    function displayDeepfakeResults(data) {
        // Reset old extraction if present
        const extractedSection = document.getElementById('extractedTextSection');
        if (extractedSection) extractedSection.style.display = 'none';

        const riskLevel = document.getElementById('riskLevel');
        riskLevel.className = '';
        
        // Apply granular risk level and color
        riskLevel.textContent = `⚡ ${data.label.toUpperCase()}`;
        
        if (data.auth_type === 'original') {
            riskLevel.classList.add('auth-original');
        } else if (data.auth_type === 'ai_generated') {
            riskLevel.classList.add('auth-ai');
        } else {
            riskLevel.classList.add('auth-deepfake');
        }

        document.getElementById('detectedLanguage').textContent = "Visual Analysis";

        const riskScore = Math.min(Math.max(data.confidence.score, 0), 100);
        const riskScoreCircle = document.getElementById('riskScoreCircle');
        const riskScoreValue = document.getElementById('riskScoreValue');

        if (riskScoreCircle) {
            riskScoreCircle.setAttribute('stroke-dasharray', `${riskScore}, 100`);
            if (data.auth_type === 'original') {
                riskScoreCircle.setAttribute('stroke', '#10b981');
            } else if (data.auth_type === 'ai_generated') {
                riskScoreCircle.setAttribute('stroke', '#8b5cf6');
            } else {
                riskScoreCircle.setAttribute('stroke', '#ef4444');
            }
        }

        if (riskScoreValue) {
            riskScoreValue.textContent = riskScore + '%';
        }

        const donut = document.getElementById('confidenceDonut');
        if (donut) {
            // Complex gradient to show multiple scores
            const ai = data.confidence.ai_score;
            const face = data.confidence.face_score;
            // Real is the remainder
            donut.style.background = `conic-gradient(#ef4444 0% ${face}%, #8b5cf6 ${face}% ${face + ai}%, #10b981 ${face + ai}% 100%)`;
        }

        // Update labels for Deepfake
        const scamLabel = document.getElementById('scamConfidenceValue')?.previousElementSibling;
        if (scamLabel) scamLabel.textContent = 'Face:';
        const aiLabel = document.getElementById('aiConfidenceValue')?.previousElementSibling;
        if (aiLabel) aiLabel.textContent = 'AI:';
        const safeLabel = document.getElementById('safeConfidenceValue')?.previousElementSibling;
        if (safeLabel) safeLabel.textContent = 'Real:';

        const scamConfVal = document.getElementById('scamConfidenceValue');
        if (scamConfVal) {
             scamConfVal.textContent = data.confidence.face_score.toFixed(1) + '%';
        }

        const aiConfVal = document.getElementById('aiConfidenceValue');
        if (aiConfVal) {
             aiConfVal.textContent = data.confidence.ai_score.toFixed(1) + '%';
        }

        const safeConfVal = document.getElementById('safeConfidenceValue');
        if (safeConfVal) {
            const realScore = Math.max(0, 100 - data.confidence.ai_score - data.confidence.face_score);
            safeConfVal.textContent = realScore.toFixed(1) + '%';
        }

        document.getElementById('statCharacters').textContent = data.frames_analyzed ? data.frames_analyzed + " Frames" : "1 Image";
        document.getElementById('statWords').textContent = "Visual";
        document.getElementById('statUrls').textContent = "Media";
        document.getElementById('statPhones').textContent = "Analysis";

        let scoreDetails = `\n(AI Score: ${data.confidence.ai_score}%, Face-Manipulation: ${data.confidence.face_score}%)`;
        let c2paExplanation = "";
        if (data.c2pa_result) {
            if (data.c2pa_result.c2pa_found) {
                c2paExplanation = `\n\n[C2PA Provenance]: Metadata present. Origin verified by ${data.c2pa_result.issuer || 'Unknown signer'} using ${data.c2pa_result.claim_generator || 'Unknown generator'}. `;
                if (data.c2pa_result.is_ai_generated) {
                    c2paExplanation += "C2PA confirms this image contains AI-generated content.";
                } else {
                    c2paExplanation += "C2PA verifies this image as an authentic original/edited asset.";
                }
            } else {
                c2paExplanation = `\n\n[C2PA Provenance]: No C2PA metadata found. ${data.c2pa_result.risk_signal}.`;
            }
        }
        document.getElementById('explanationText').textContent = data.explanation + scoreDetails + c2paExplanation;

        document.getElementById('indicatorsSection').style.display = 'block';
        document.getElementById('keywordsSection').style.display = 'none';
        document.getElementById('urlsSection').style.display = 'none';
        document.getElementById('phonesSection').style.display = 'none';

        const urlScanSection = document.getElementById('urlScanSection');
        if (urlScanSection) {
            urlScanSection.style.display = 'none';
        }

        // Map indicators to media artifacts
        setIndicator('indUrgency', data.confidence.ai_score > 70);
        const indUrgencyEl = document.getElementById('indUrgency');
        if (indUrgencyEl && indUrgencyEl.previousElementSibling) {
             indUrgencyEl.previousElementSibling.textContent = 'AI Generation Patterns';
        }
        
        setIndicator('indFinancial', data.confidence.face_score > 70);
        const indFinEl = document.getElementById('indFinancial');
        if (indFinEl && indFinEl.previousElementSibling) {
             indFinEl.previousElementSibling.textContent = 'Facial Manipulation';
        }
        
        setIndicator('indAction', false);
        setIndicator('indThreats', false);
        setIndicator('indPersonal', false);
        setIndicator('indLinks', false);

        displayC2PaResults(data.c2pa_result, data.verdict);

        resultsContainer.style.display = 'block';
        resultsContainer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }

    function displayC2PaResults(c2pa, verdict) {
        const c2paCard = document.getElementById('c2paCard');
        if (!c2paCard) return;

        if (window.authRole !== 'admin') {
            c2paCard.style.display = 'none';
            return;
        }

        if (!c2pa) {
            c2paCard.style.display = 'none';
            return;
        }

        c2paCard.style.display = 'block';

        const icon = document.getElementById('c2paIcon');
        const badge = document.getElementById('c2paStatusBadge');
        const riskSignal = document.getElementById('c2paRiskSignal');
        const details = document.getElementById('c2paDetails');

        // Reset elements
        icon.className = 'bi';
        badge.className = 'badge px-3 py-2 rounded-pill';
        badge.classList.remove('bg-success', 'bg-warning', 'bg-secondary', 'text-dark');
        
        if (c2pa.c2pa_found) {
            badge.textContent = 'Metadata Present';
            riskSignal.textContent = c2pa.risk_signal;
            details.style.display = 'block';

            if (c2pa.is_ai_generated) {
                icon.classList.add('bi-shield-exclamation', 'text-warning');
                badge.classList.add('bg-warning', 'text-dark');
            } else {
                icon.classList.add('bi-shield-fill-check', 'text-success');
                badge.classList.add('bg-success');
            }

            document.getElementById('c2paGenerator').textContent = c2pa.claim_generator || 'Unknown';
            document.getElementById('c2paIssuer').textContent = c2pa.issuer || 'Unknown';
            document.getElementById('c2paTime').textContent = c2pa.signing_time ? new Date(c2pa.signing_time).toLocaleString() : 'N/A';
            document.getElementById('c2paAiVerdict').textContent = c2pa.is_ai_generated ? '⚠️ AI-Generated Content Detected' : '✅ Verified Authentic Content';
            
            const assertionsList = document.getElementById('c2paAssertionsList');
            assertionsList.innerHTML = '';
            if (c2pa.assertions && c2pa.assertions.length > 0) {
                c2pa.assertions.forEach(assertion => {
                    const span = document.createElement('span');
                    span.className = 'badge bg-secondary-subtle border text-secondary small px-2 py-1 rounded';
                    span.textContent = assertion;
                    assertionsList.appendChild(span);
                });
            } else {
                assertionsList.innerHTML = '<span class="text-custom-subtle small opacity-75">No specific assertions listed.</span>';
            }
        } else {
            badge.textContent = 'Not Found';
            badge.classList.add('bg-secondary');
            icon.classList.add('bi-shield-slash', 'text-muted');
            riskSignal.textContent = c2pa.risk_signal || 'No C2PA metadata found in this image.';
            details.style.display = 'none';
        }

        // Render verdict flags if present
        const flagsSection = document.getElementById('c2paVerdictFlagsSection');
        const flagsList = document.getElementById('c2paVerdictFlags');
        
        if (flagsSection && flagsList) {
            if (verdict && verdict.flags && verdict.flags.length > 0) {
                flagsSection.style.display = 'block';
                flagsList.innerHTML = '';
                verdict.flags.forEach(flag => {
                    const li = document.createElement('li');
                    li.className = 'd-flex align-items-center gap-2 small mb-1';
                    
                    let iconClass = 'bi-info-circle text-info';
                    if (flag.includes('confirms AI') || flag.includes('blocked')) {
                        iconClass = 'bi-exclamation-triangle-fill text-warning';
                    } else if (flag.includes('metadata found') || flag.includes('unverifiable')) {
                        iconClass = 'bi-question-circle text-muted';
                    } else if (flag.includes('very high')) {
                        iconClass = 'bi-award text-success';
                    }
                    
                    li.innerHTML = `<i class="bi ${iconClass}"></i> <span class="text-body">${escapeHtml(flag)}</span>`;
                    flagsList.appendChild(li);
                });
            } else {
                flagsSection.style.display = 'none';
            }
        }
    }

    function displayResults(data) {
        // Risk Level
        const riskLevel = document.getElementById('riskLevel');
        const prediction = data.prediction.toUpperCase();
        riskLevel.textContent = `🎯 ${prediction}`;

        // Apply color class
        riskLevel.className = '';
        if (prediction === 'SAFE') {
            riskLevel.classList.add('risk-safe');
        } else if (prediction === 'SUSPICIOUS') {
            riskLevel.classList.add('risk-suspicious');
        } else {
            riskLevel.classList.add('risk-scam');
        }

        // Detected Language
        let displayName = data.language;
        if (data.language_code && data.language_code !== 'unknown') {
            try {
                const names = new Intl.DisplayNames(['en'], { type: 'language' });
                // Make sure the first letter is capitalized for consistency
                const formattedName = names.of(data.language_code);
                displayName = formattedName.charAt(0).toUpperCase() + formattedName.slice(1);
            } catch (e) {
                console.warn('Could not format language code:', e);
            }
        }
        document.getElementById('detectedLanguage').textContent = displayName;

        // Risk Score
        const riskScore = Math.min(Math.max(data.risk_score, 0), 100);
        const riskScoreCircle = document.getElementById('riskScoreCircle');
        const riskScoreValue = document.getElementById('riskScoreValue');

        if (riskScoreCircle) {
            riskScoreCircle.setAttribute('stroke-dasharray', `${riskScore}, 100`);

            // Color the progress circle based on risk
            if (riskScore >= 70) {
                riskScoreCircle.setAttribute('stroke', '#ef4444');
            } else if (riskScore >= 40) {
                riskScoreCircle.setAttribute('stroke', '#f59e0b');
            } else {
                riskScoreCircle.setAttribute('stroke', '#10b981');
            }
        }

        if (riskScoreValue) {
            riskScoreValue.textContent = riskScore + '%';
        }

        // Combined Confidence Chart
        const scamConf = data.confidence.scam;
        const safeConf = data.confidence.safe;

        const donut = document.getElementById('confidenceDonut');
        if (donut) {
            donut.style.background = `conic-gradient(#ef4444 0% ${scamConf}%, #10b981 ${scamConf}% 100%)`;
        }
        
        // Update labels for Text/Scam
        const scamLabel = document.getElementById('scamConfidenceValue')?.previousElementSibling;
        if (scamLabel) scamLabel.textContent = 'Scam:';
        const aiLabel = document.getElementById('aiConfidenceValue')?.previousElementSibling;
        if (aiLabel) aiLabel.textContent = 'N/A:';
        const safeLabel = document.getElementById('safeConfidenceValue')?.previousElementSibling;
        if (safeLabel) safeLabel.textContent = 'Safe:';

        const scamConfVal = document.getElementById('scamConfidenceValue');
        if (scamConfVal) scamConfVal.textContent = scamConf + '%';

        const safeConfVal = document.getElementById('safeConfidenceValue');
        if (safeConfVal) safeConfVal.textContent = safeConf + '%';

        // Message Statistics
        document.getElementById('statCharacters').textContent = data.stats.characters;
        document.getElementById('statWords').textContent = data.stats.words;
        document.getElementById('statUrls').textContent = data.stats.urls;
        document.getElementById('statPhones').textContent = data.stats.phones;

        // Explanation
        let c2paExplanation = "";
        if (data.c2pa_result) {
            if (data.c2pa_result.c2pa_found) {
                c2paExplanation = `\n\n[C2PA Provenance]: Metadata present. Origin verified by ${data.c2pa_result.issuer || 'Unknown signer'} using ${data.c2pa_result.claim_generator || 'Unknown generator'}. `;
                if (data.c2pa_result.is_ai_generated) {
                    c2paExplanation += "C2PA confirms this image contains AI-generated content.";
                } else {
                    c2paExplanation += "C2PA verifies this image as an authentic original/edited asset.";
                }
            } else {
                c2paExplanation = `\n\n[C2PA Provenance]: No C2PA metadata found. ${data.c2pa_result.risk_signal}.`;
            }
        }
        document.getElementById('explanationText').textContent = data.explanation + c2paExplanation;

        // URL Scan Results (if available)
        displayUrlScans(data.url_scans);

        // Detected Indicators
        const indicatorsSection = document.getElementById('indicatorsSection');
        let hasIndicators = false;

        // Keywords
        if (data.suspicious_keywords && data.suspicious_keywords.length > 0) {
            hasIndicators = true;
            const keywordsSection = document.getElementById('keywordsSection');
            const keywordsList = document.getElementById('keywordsList');

            keywordsList.innerHTML = '';
            data.suspicious_keywords.slice(0, 10).forEach(keyword => {
                const badge = document.createElement('span');
                badge.className = 'badge-keyword';
                badge.textContent = keyword;
                keywordsList.appendChild(badge);
            });

            keywordsSection.style.display = 'block';
        } else {
            document.getElementById('keywordsSection').style.display = 'none';
        }

        // URLs
        if (data.urls_found && data.urls_found.length > 0) {
            hasIndicators = true;
            const urlsSection = document.getElementById('urlsSection');
            const urlsList = document.getElementById('urlsList');

            urlsList.innerHTML = '';
            data.urls_found.forEach(url => {
                const li = document.createElement('li');
                li.innerHTML = `<code class="text-primary">${escapeHtml(url)}</code>`;
                urlsList.appendChild(li);
            });

            urlsSection.style.display = 'block';
        } else {
            document.getElementById('urlsSection').style.display = 'none';
        }

        // Phone Numbers
        if (data.phone_numbers_found && data.phone_numbers_found.length > 0) {
            hasIndicators = true;
            const phonesSection = document.getElementById('phonesSection');
            const phonesList = document.getElementById('phonesList');

            phonesList.innerHTML = '';
            data.phone_numbers_found.forEach(phone => {
                const li = document.createElement('li');
                li.innerHTML = `<code class="text-primary">${escapeHtml(phone)}</code>`;
                phonesList.appendChild(li);
            });

            phonesSection.style.display = 'block';
        } else {
            document.getElementById('phonesSection').style.display = 'none';
        }

        // Show/hide indicators section
        indicatorsSection.style.display = hasIndicators ? 'block' : 'none';

        // Restore Urgency Tactics label in case Deepfake changed it
        const indUrgencyEl = document.getElementById('indUrgency');
        if (indUrgencyEl && indUrgencyEl.previousElementSibling) {
             indUrgencyEl.previousElementSibling.textContent = 'Urgency Tactics';
        }

        // Risk Indicators
        const indicators = data.indicators;
        setIndicator('indUrgency', indicators.has_urgency);
        setIndicator('indFinancial', indicators.has_financial_terms);
        setIndicator('indAction', indicators.has_action_required);
        setIndicator('indThreats', indicators.has_threats);
        setIndicator('indPersonal', indicators.requests_personal_info);
        setIndicator('indLinks', indicators.contains_urls);

        displayC2PaResults(data.c2pa_result, data.verdict);

        // Show results with animation
        resultsContainer.style.display = 'block';
        resultsContainer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }

    function displayUrlScans(urlScans) {
        if (!urlScans || urlScans.length === 0) {
            return;
        }

        // Create or update URL scan section
        let urlScanSection = document.getElementById('urlScanSection');

        if (!urlScanSection) {
            urlScanSection = document.createElement('div');
            urlScanSection.id = 'urlScanSection';
            urlScanSection.className = 'card glass-card mb-4';

            // Insert after indicators section
            const indicatorsSection = document.getElementById('indicatorsSection');
            indicatorsSection.parentNode.insertBefore(urlScanSection, indicatorsSection.nextSibling);
        }

        let html = `
            <div class="card-body p-4">
                <h3 class="h5 mb-4">🔗 URL Security Analysis</h3>
        `;

        urlScans.forEach((scan, index) => {
            const riskColor = scan.risk_level === 'HIGH' ? 'danger' : scan.risk_level === 'MEDIUM' ? 'warning' : 'success';

            html += `
                <div class="result-box mb-3">
                    <div class="d-flex justify-content-between align-items-center mb-2">
                        <code class="text-primary">${escapeHtml(scan.url)}</code>
                        <span class="badge bg-${riskColor}">${scan.risk_level} RISK</span>
                    </div>
                    <div class="progress mb-2" style="height: 20px;">
                        <div class="progress-bar bg-${riskColor}" style="width: ${scan.risk_score}%">
                            ${scan.risk_score}%
                        </div>
                    </div>
                    ${scan.warnings && scan.warnings.length > 0 ? `
                        <div class="small text-custom-subtle">
                            <strong>⚠️ Warnings:</strong>
                            <ul class="mb-0 mt-1">
                                ${scan.warnings.slice(0, 3).map(w => `<li>${escapeHtml(w)}</li>`).join('')}
                            </ul>
                        </div>
                    ` : ''}
                </div>
            `;
        });

        html += '</div>';
        urlScanSection.innerHTML = html;
        urlScanSection.style.display = 'block';
    }

    function setIndicator(elementId, value) {
        const element = document.getElementById(elementId);
        if (element) {
            element.textContent = value ? 'Yes' : 'No';
            element.className = 'indicator-value ' + (value ? 'indicator-yes' : 'indicator-no');
        }
    }

    function escapeHtml(text) {
        const map = {
            '&': '&amp;',
            '<': '&lt;',
            '>': '&gt;',
            '"': '&quot;',
            "'": '&#039;'
        };
        return String(text).replace(/[&<>"']/g, m => map[m]);
    }

    // Character Counter
    if (messageInput) {
        const charCount = document.getElementById('charCount');
        messageInput.addEventListener('input', function () {
            if (charCount) {
                charCount.textContent = this.value.length + ' characters';
            }
        });
    }

    // Dark Mode Toggle
    const darkModeToggle = document.getElementById('darkModeToggle');
    const themeIcon = document.getElementById('themeIcon');

    // Check saved theme initially
    const savedTheme = localStorage.getItem('prism-theme');
    if (savedTheme === 'dark') {
        document.body.setAttribute('data-theme', 'dark');
        if (themeIcon) {
            themeIcon.className = 'bi bi-sun-fill text-warning';
        }
    }

    if (darkModeToggle) {
        darkModeToggle.addEventListener('click', () => {
            const currentTheme = document.body.getAttribute('data-theme');
            let newTheme = 'dark';

            if (currentTheme === 'dark') {
                newTheme = 'light';
                document.body.removeAttribute('data-theme');
                if (themeIcon) themeIcon.className = 'bi bi-moon-fill';
            } else {
                document.body.setAttribute('data-theme', 'dark');
                if (themeIcon) themeIcon.className = 'bi bi-sun-fill text-warning';
            }
            localStorage.setItem('prism-theme', newTheme);
        });
    }

    // Sticky Navbar Shrink
    window.addEventListener('scroll', function () {
        const navbar = document.querySelector('.navbar');
        if (navbar) {
            if (window.scrollY > 30) {
                navbar.classList.add('navbar-shrink');
            } else {
                navbar.classList.remove('navbar-shrink');
            }
        }
    });

});
