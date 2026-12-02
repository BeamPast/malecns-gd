#include <Geode/Geode.hpp>
#include <Geode/modify/PlayLayer.hpp>
#include <fstream>
#include <vector>
#include <cstdint>
#include <cmath>

using namespace geode::prelude;

struct ConnectomeBrain {
    bool loaded = false;
    uint32_t numNeurons = 0;
    uint32_t numSynapses = 0;

    // Sparse CSR Matrix (Row pointers, Column indices, Synaptic weights)
    std::vector<uint32_t> rowPtr;
    std::vector<uint32_t> colIdx;
    std::vector<float> weights;

    // LIF Neuron States
    std::vector<float> vMem;      // Membrane potential (mV)
    std::vector<uint8_t> spikes;  // Binary spike output (0 or 1)
    std::vector<uint32_t> inputNeuronIds;
    std::vector<uint32_t> motorNeuronIds;

    // LIF Constants (Drosophila standard parameters)
    const float vRest = -52.0f;
    const float vThresh = -45.0f;
    const float vReset = -52.0f;
    const float tauMem = 20.0f;   // ms
    const float dt = 1.0f;        // ms step

    bool loadFromBinary(const std::filesystem::path& path) {
        std::ifstream file(path, std::ios::binary);
        if (!file.is_open()) return false;

        uint32_t numInputs = 0, numMotors = 0;
        file.read(reinterpret_cast<char*>(&numNeurons), sizeof(uint32_t));
        file.read(reinterpret_cast<char*>(&numSynapses), sizeof(uint32_t));
        file.read(reinterpret_cast<char*>(&numInputs), sizeof(uint32_t));
        file.read(reinterpret_cast<char*>(&numMotors), sizeof(uint32_t));

        rowPtr.resize(numNeurons + 1);
        colIdx.resize(numSynapses);
        weights.resize(numSynapses);
        inputNeuronIds.resize(numInputs);
        motorNeuronIds.resize(numMotors);

        file.read(reinterpret_cast<char*>(rowPtr.data()), rowPtr.size() * sizeof(uint32_t));
        file.read(reinterpret_cast<char*>(colIdx.data()), colIdx.size() * sizeof(uint32_t));
        file.read(reinterpret_cast<char*>(weights.data()), weights.size() * sizeof(float));
        file.read(reinterpret_cast<char*>(inputNeuronIds.data()), numInputs * sizeof(uint32_t));
        file.read(reinterpret_cast<char*>(motorNeuronIds.data()), numMotors * sizeof(uint32_t));

        resetState();
        loaded = true;
        return true;
    }

    void resetState() {
        vMem.assign(numNeurons, vRest);
        spikes.assign(numNeurons, 0);
    }

    // Steps the connectome forward by 1 tick and returns motor spike count
    int step(const std::vector<float>& visualGrid) {
        if (!loaded) return 0;

        std::vector<float> nextV(numNeurons, vRest);
        std::vector<uint8_t> nextSpikes(numNeurons, 0);
        const float decay = std::exp(-dt / tauMem);

        // 1. Synaptic integration + leak (Parallelized across CPU cores)
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < static_cast<int>(numNeurons); ++i) {
            float synCurrent = 0.0f;
            for (uint32_t idx = rowPtr[i]; idx < rowPtr[i + 1]; ++idx) {
                if (spikes[colIdx[idx]]) {
                    synCurrent += weights[idx];
                }
            }
            nextV[i] = vRest + (vMem[i] - vRest) * decay + synCurrent;
        }

        // 2. Inject visual stimuli into optic lobe input neurons
        size_t count = std::min(visualGrid.size(), inputNeuronIds.size());
        for (size_t i = 0; i < count; ++i) {
            nextV[inputNeuronIds[i]] += visualGrid[i] * 15.0f; // Current injection
        }

        // 3. Threshold & spike generation
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < static_cast<int>(numNeurons); ++i) {
            if (nextV[i] >= vThresh) {
                nextSpikes[i] = 1;
                nextV[i] = vReset;
            }
        }

        vMem = std::move(nextV);
        spikes = std::move(nextSpikes);

        // 4. Read out descending motor neurons (e.g., DNp01)
        int motorSpikes = 0;
        for (uint32_t mId : motorNeuronIds) {
            if (mId < numNeurons && spikes[mId]) {
                motorSpikes++;
            }
        }
        return motorSpikes;
    }
};

static ConnectomeBrain g_brain;

$on_mod(Loaded) {
    auto resPath = Mod::get()->getResourcesDir() / "connectome.bin";
    if (g_brain.loadFromBinary(resPath)) {
        log::info("Loaded MaleCNS connectome: {} neurons, {} synapses", g_brain.numNeurons, g_brain.numSynapses);
    } else {
        log::error("Failed to load connectome.bin from resources!");
    }
}

class $modify(BrainPlayLayer, PlayLayer) {
    struct Fields {
        bool isHoldingJump = false;
    };

    void resetLevel() {
        PlayLayer::resetLevel();
        g_brain.resetState();
        m_fields->isHoldingJump = false;
    }

    void update(float dt) {
        PlayLayer::update(dt);

        if (!g_brain.loaded || !m_player1 || m_player1->m_isDead) return;

        // Build a 16x10 visual grid (160 cells) ahead of the player
        constexpr int GRID_W = 16;
        constexpr int GRID_H = 10;
        constexpr float CELL_SIZE = 30.0f; // 1 GD block = 30 units
        std::vector<float> visualGrid(GRID_W * GRID_H, 0.0f);

        CCPoint playerPos = m_player1->getPosition();

        // Scan active objects in the level
        for (auto* obj : CCArrayExt<GameObject*>(m_objects)) {
            if (!obj) continue;
            CCPoint objPos = obj->getPosition();
            float dx = objPos.x - playerPos.x;
            float dy = objPos.y - playerPos.y + (GRID_H * CELL_SIZE * 0.5f);

            // Only process objects in the forward lookahead window
            if (dx >= 0.0f && dx < GRID_W * CELL_SIZE && dy >= 0.0f && dy < GRID_H * CELL_SIZE) {
                int gx = static_cast<int>(dx / CELL_SIZE);
                int gy = static_cast<int>(dy / CELL_SIZE);
                int cellIdx = gy * GRID_W + gx;

                // Encode hazards (spikes = 1.0) and solid blocks (0.5)
                if (obj->m_objectType == GameObjectType::Hazard) {
                    visualGrid[cellIdx] = 1.0f;
                } else if (obj->m_objectType == GameObjectType::Solid) {
                    visualGrid[cellIdx] = std::max(visualGrid[cellIdx], 0.5f);
                }
            }
        }

        // Step the fly brain and check motor readout threshold
        int motorActivity = g_brain.step(visualGrid);
        bool shouldJump = (motorActivity >= 2); // Tune threshold to your readout neurons

        if (shouldJump && !m_fields->isHoldingJump) {
            this->pushButton(1, true);
            m_fields->isHoldingJump = true;
        } else if (!shouldJump && m_fields->isHoldingJump) {
            this->releaseButton(1, true);
            m_fields->isHoldingJump = false;
        }
    }
};
