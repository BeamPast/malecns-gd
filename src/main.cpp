#include <Geode/Geode.hpp>
#include <Geode/modify/PlayLayer.hpp>
#include <vector>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <algorithm>

using namespace geode::prelude;

struct ConnectomeBrain {
    bool loaded = false;
    uint32_t numNeurons = 0;
    uint32_t numSynapses = 0;

    std::vector<uint32_t> rowPtr;
    std::vector<uint32_t> colIdx;
    std::vector<float> weights;

    std::vector<float> vMem;
    std::vector<uint8_t> spikes;
    std::vector<uint32_t> inputNeuronIds;
    std::vector<uint32_t> motorNeuronIds;

    const float vRest = -52.0f;
    const float vThresh = -45.0f;
    const float vReset = -52.0f;
    const float tauMem = 20.0f;
    const float dt = 1.0f;

    bool loadFromBinary(const auto& path) {
        auto res = geode::utils::file::readBinary(path);
        if (!res) return false;

        const auto& bytes = res.unwrap();
        if (bytes.size() < 4 * sizeof(uint32_t)) return false;

        size_t offset = 0;
        auto readVal = [&](auto& dst) {
            std::memcpy(&dst, bytes.data() + offset, sizeof(dst));
            offset += sizeof(dst);
        };

        uint32_t numInputs = 0, numMotors = 0;
        readVal(numNeurons);
        readVal(numSynapses);
        readVal(numInputs);
        readVal(numMotors);

        size_t expectedSize = offset
            + (numNeurons + 1) * sizeof(uint32_t)
            + numSynapses * sizeof(uint32_t)
            + numSynapses * sizeof(float)
            + numInputs * sizeof(uint32_t)
            + numMotors * sizeof(uint32_t);

        if (bytes.size() < expectedSize) return false;

        rowPtr.resize(numNeurons + 1);
        colIdx.resize(numSynapses);
        weights.resize(numSynapses);
        inputNeuronIds.resize(numInputs);
        motorNeuronIds.resize(numMotors);

        auto readVec = [&](auto& vec) {
            size_t byteLen = vec.size() * sizeof(vec[0]);
            std::memcpy(vec.data(), bytes.data() + offset, byteLen);
            offset += byteLen;
        };

        readVec(rowPtr);
        readVec(colIdx);
        readVec(weights);
        readVec(inputNeuronIds);
        readVec(motorNeuronIds);

        resetState();
        loaded = true;
        return true;
    }

    void resetState() {
        vMem.assign(numNeurons, vRest);
        spikes.assign(numNeurons, 0);
    }

    int step(const std::vector<float>& visualGrid) {
        if (!loaded) return 0;

        std::vector<float> nextV(numNeurons, vRest);
        std::vector<uint8_t> nextSpikes(numNeurons, 0);
        const float decay = std::exp(-dt / tauMem);

        for (uint32_t i = 0; i < numNeurons; ++i) {
            float synCurrent = 0.0f;
            for (uint32_t idx = rowPtr[i]; idx < rowPtr[i + 1]; ++idx) {
                if (spikes[colIdx[idx]]) {
                    synCurrent += weights[idx];
                }
            }
            nextV[i] = vRest + (vMem[i] - vRest) * decay + synCurrent;
        }

        size_t count = std::min(visualGrid.size(), inputNeuronIds.size());
        for (size_t i = 0; i < count; ++i) {
            uint32_t inId = inputNeuronIds[i];
            if (inId < numNeurons) {
                nextV[inId] += visualGrid[i] * 15.0f;
            }
        }

        for (uint32_t i = 0; i < numNeurons; ++i) {
            if (nextV[i] >= vThresh) {
                nextSpikes[i] = 1;
                nextV[i] = vReset;
            }
        }

        vMem = std::move(nextV);
        spikes = std::move(nextSpikes);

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

        if (!g_brain.loaded || !m_player1 || m_player1->m_isDead || !m_objects) return;

        constexpr int GRID_W = 16;
        constexpr int GRID_H = 10;
        constexpr float CELL_SIZE = 30.0f;
        std::vector<float> visualGrid(GRID_W * GRID_H, 0.0f);

        CCPoint playerPos = m_player1->getPosition();

        for (unsigned int idx = 0; idx < m_objects->count(); ++idx) {
            auto* obj = static_cast<GameObject*>(m_objects->objectAtIndex(idx));
            if (!obj) continue;

            CCPoint objPos = obj->getPosition();
            float dx = objPos.x - playerPos.x;
            float dy = objPos.y - playerPos.y + (GRID_H * CELL_SIZE * 0.5f);

            if (dx >= 0.0f && dx < GRID_W * CELL_SIZE && dy >= 0.0f && dy < GRID_H * CELL_SIZE) {
                int gx = static_cast<int>(dx / CELL_SIZE);
                int gy = static_cast<int>(dy / CELL_SIZE);
                int cellIdx = gy * GRID_W + gx;

                if (obj->m_objectType == GameObjectType::Hazard) {
                    visualGrid[cellIdx] = 1.0f;
                } else {
                    visualGrid[cellIdx] = std::max(visualGrid[cellIdx], 0.5f);
                }
            }
        }

        int motorActivity = g_brain.step(visualGrid);
        bool shouldJump = (motorActivity >= 2);

        if (shouldJump && !m_fields->isHoldingJump) {
            this->handleButton(true, 1, true);
            m_fields->isHoldingJump = true;
        } else if (!shouldJump && m_fields->isHoldingJump) {
            this->handleButton(false, 1, true);
            m_fields->isHoldingJump = false;
        }
    }
};
