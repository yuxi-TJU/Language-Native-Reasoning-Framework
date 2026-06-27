// Global variables
let configEditor, promptEditor, promptPreviewEditor;
let isGenerating = false;
let generationCache = [];

// Initialize when document is ready
document.addEventListener('DOMContentLoaded', () => {
    initializeEditors();
    loadConfig();
    loadPrompt('template');
    updateGenerationList();
    startProgressPolling();
});

// Initialize CodeMirror editors
function initializeEditors() {
    // Config editor initialization
    configEditor = CodeMirror(document.getElementById('configEditor'), {
        mode: 'javascript',
        theme: 'default',
        lineNumbers: true,
        autoCloseBrackets: true,
        matchBrackets: true,
        tabSize: 2,
        extraKeys: {
            "Ctrl-S": function(cm) {
                updateConfig();
            }
        }
    });

    // Prompt editor initialization
    promptEditor = CodeMirror(document.getElementById('promptEditor'), {
        mode: 'javascript',
        theme: 'default',
        lineNumbers: true,
        lineWrapping: true,
        tabSize: 2,
        extraKeys: {
            "Ctrl-S": function(cm) {
                updatePrompt();
            }
        }
    });

    // Prompt preview editor initialization
    promptPreviewEditor = CodeMirror(document.getElementById('promptPreviewEditor'), {
        mode: 'javascript',
        theme: 'default',
        lineNumbers: true,
        lineWrapping: true,
        tabSize: 2,
        readOnly: true
    });

    // Handle prompt selection change
    document.getElementById('promptSelect').addEventListener('change', (e) => {
        loadPrompt(e.target.value);
    });

    // Initial prompt preview load
    refreshPromptPreview();
}

// API Calls
async function apiCall(endpoint, method = 'GET', body = null) {
    try {
        const options = {
            method,
            headers: {
                'Content-Type': 'application/json'
            }
        };
        if (body) {
            options.body = JSON.stringify(body);
        }
        const response = await fetch(`/api/${endpoint}`, options);
        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || `API call failed: ${response.statusText}`);
        }
        return await response.json();
    } catch (error) {
        console.error('API call error:', error);
        updateStatus(`Error: ${error.message}`, 'error');
        throw error;
    }
}

// Configuration Management
async function loadConfig() {
    try {
        const config = await apiCall('config');
        configEditor.setValue(JSON.stringify(config, null, 2));
        updateStatus('Configuration loaded successfully');
    } catch (error) {
        updateStatus('Failed to load configuration', 'error');
    }
}

async function updateConfig() {
    try {
        const config = JSON.parse(configEditor.getValue());
        await apiCall('config', 'POST', {
            config,
            save: true
        });
        updateStatus('Configuration updated successfully', 'success');
        refreshPromptPreview();
    } catch (error) {
        updateStatus('Failed to update configuration: ' + error.message, 'error');
    }
}

// Prompt Management
async function loadPrompt(templateName) {
    try {
        const response = await apiCall(`prompt/${templateName}`);
        promptEditor.setValue(response.content);
        updateStatus(`Loaded ${templateName} prompt`);
        refreshPromptPreview();
    } catch (error) {
        updateStatus(`Failed to load ${templateName} prompt`, 'error');
    }
}

async function updatePrompt() {
    try {
        const templateName = document.getElementById('promptSelect').value;
        const content = promptEditor.getValue();
        await apiCall('prompt', 'POST', {
            template_name: templateName,
            content
        });
        updateStatus('Prompt updated successfully', 'success');
        refreshPromptPreview();
    } catch (error) {
        updateStatus('Failed to update prompt', 'error');
    }
}

// Prompt Preview
async function refreshPromptPreview() {
    try {
        const response = await apiCall('prompt/preview');
        promptPreviewEditor.setValue(response.preview);
        updateStatus('Preview updated', 'success');
    } catch (error) {
        updateStatus('Failed to update preview', 'error');
    }
}

// Generation Management
async function startGeneration() {
    try {
        if (isGenerating) {
            updateStatus('Generation already in progress', 'warning');
            return;
        }

        await apiCall('generation/start', 'POST');
        isGenerating = true;
        document.getElementById('startButton').disabled = true;
        updateStatus('Generation started', 'success');
    } catch (error) {
        updateStatus('Failed to start generation', 'error');
    }
}

async function updateGenerationList() {
    try {
        const response = await apiCall('generation/list');
        generationCache = response.generations.sort((a, b) => 
            b.epoch - a.epoch || b.iteration - a.iteration
        );
        
        const select = document.getElementById('generationSelect');
        select.innerHTML = '';
        
        if (generationCache.length === 0) {
            select.innerHTML = '<option disabled>No generations available</option>';
            document.getElementById('generationResult').innerHTML = 
                '<div class="alert alert-info">No generations available yet.</div>';
            return;
        }

        generationCache.forEach(gen => {
            const option = document.createElement('option');
            option.value = `${gen.epoch}_${gen.iteration}`;
            option.textContent = `Epoch ${gen.epoch}, Iteration ${gen.iteration}`;
            select.appendChild(option);
        });

        // Show the latest generation by default
        select.selectedIndex = 0;
        showSelectedGeneration();
    } catch (error) {
        updateStatus('Failed to load generations', 'error');
    }
}

function showSelectedGeneration() {
    const select = document.getElementById('generationSelect');
    const selectedValue = select.value;
    if (!selectedValue) return;

    const [epoch, iteration] = selectedValue.split('_').map(Number);
    const generation = generationCache.find(
        gen => gen.epoch === epoch && gen.iteration === iteration
    );

    if (generation) {
        document.getElementById('generationResult').innerHTML = `
            <pre>${generation.content}</pre>
        `;
    }
}

// Query Management
async function submitQuery() {
    try {
        const queryInput = document.getElementById('queryInput');
        const query = queryInput.value.trim();
        
        if (!query) {
            updateStatus('Please enter a query', 'warning');
            return;
        }

        const response = await apiCall('query', 'POST', { query });
        document.getElementById('queryResult').innerHTML = `<pre>${response.answer}</pre>`;
        updateStatus('Query processed successfully', 'success');
        
        // Clear input after successful query
        queryInput.value = '';
    } catch (error) {
        updateStatus('Failed to process query', 'error');
    }
}

// Progress Monitoring
function startProgressPolling() {
    setInterval(async () => {
        if (isGenerating) {
            try {
                const progress = await apiCall('generation/progress');
                updateProgress(progress);
            } catch (error) {
                console.error('Progress polling error:', error);
            }
        }
    }, 1000);
}

function updateProgress(progress) {
    const percent = (progress.iteration / progress.total_iterations) * 100;
    const progressBar = document.getElementById('generationProgress');
    progressBar.style.width = `${percent}%`;
    progressBar.setAttribute('aria-valuenow', percent);
    
    document.getElementById('generationStatus').textContent = progress.status;
    
    if (progress.status === 'idle') {
        isGenerating = false;
        document.getElementById('startButton').disabled = false;
        updateGenerationList();
    }
}

// Status Updates
function updateStatus(message, type = 'info') {
    const statusText = document.getElementById('statusText');
    statusText.textContent = message;
    
    // Remove all existing status classes
    statusText.classList.remove('text-success', 'text-danger', 'text-warning', 'text-info');
    
    // Add appropriate status class
    switch (type) {
        case 'success':
            statusText.classList.add('text-success');
            break;
        case 'error':
            statusText.classList.add('text-danger');
            break;
        case 'warning':
            statusText.classList.add('text-warning');
            break;
        default:
            statusText.classList.add('text-info');
    }
}