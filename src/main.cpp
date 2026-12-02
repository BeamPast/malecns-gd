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
    uint32_t numNeurons = 0, numSynapses = 0;
    int lastTotalSpikes = 0;
    std::vector<uint32_t> rowPtr, colIdx, inputNeuronIds, motorNeuronIds;
    std::vector<float> weights, vMem;
    std::vector<uint8_t> spikes;

    const float vRest = -52.0f, vThresh = -45.0f, vReset = -52.0f, tauMem = 20.0f, dt = 1.0f;

    bool loadFromBinary(const auto& path) {
        auto res = geode::utils::file::readBinary(path);
        if (!res) return false;
        const auto& bytes = res.unwrap();
        if (bytes.size() < 16) return false;

        size_t offset = 0;
        auto readVal = [&](auto& dst) { std::memcpy(&dst, bytes.data() + offset, sizeof(dst)); offset += sizeof(dst); };
        uint32_t numInputs = 0, numMotors = 0;
        readVal(numNeurons); readVal(numSynapses); readVal(numInputs); readVal(numMotors);

        size_t expected = offset + (numNeurons + 1) * 4 + numSynapses * 8 + (numInputs + numMotors) * 4;
        if (bytes.size() < expected) return false;

        rowPtr.resize(numNeurons + 1); colIdx.resize(numSynapses); weights.resize(numSynapses);
        inputNeuronIds.resize(numInputs); motorNeuronIds.resize(numMotors);

        auto readVec = [&](auto& v) { size_t n = v.size() * sizeof(v[0]); std::memcpy(v.data(), bytes.data() + offset, n); offset += n; };
        readVec(rowPtr); readVec(colIdx); readVec(weights); readVec(inputNeuronIds); readVec(motorNeuronIds);

        resetState();
        loaded = true;
        return true;
    }

    void resetState() {
        vMem.assign(numNeurons, vRest);
        spikes.assign(numNeurons, 0);
        lastTotalSpikes = 0;
    }

    int step(const std::vector<float>& grid) {
        if (!loaded) return 0;
        std::vector<float> nextV(numNeurons, vRest);
        std::vector<uint8_t> nextSpikes(numNeurons, 0);
        const float decay = std::exp(-dt / tauMem);

        for (uint32_t i = 0; i < numNeurons; ++i) {
            float cur = 0.0f;
            for (uint32_t idx = rowPtr[i]; idx < rowPtr[i + 1]; ++idx)
                if (spikes[colIdx[idx]]) cur += weights[idx];
            nextV[i] = vRest + (vMem[i] - vRest) * decay + cur;
        }

        size_t count = std::min(grid.size(), inputNeuronIds.size());
        for (size_t i = 0; i < count; ++i)
            if (inputNeuronIds[i] < numNeurons && grid[i] > 0.0f)
                nextV[inputNeuronIds[i]] += grid[i] * 25.0f;

        int total = 0;
        for (uint32_t i = 0; i < numNeurons; ++i) {
            if (nextV[i] >= vThresh) { nextSpikes[i] = 1; nextV[i] = vReset; total++; }
        }

        vMem = std::move(nextV); spikes = std::move(nextSpikes); lastTotalSpikes = total;

        int motor = 0;
        for (uint32_t mId : motorNeuronIds)
            if (mId < numNeurons && spikes[mId]) motor++;
        return motor;
    }
};

static ConnectomeBrain g_brain;

$on_mod(Loaded) {
    g_brain.loadFromBinary(Mod::get()->getResourcesDir() / "connectome.bin");
}

class $modify(BrainPlayLayer, PlayLayer) {
    struct Fields {
        bool isHoldingJump = false;
        int jumpHoldFrames = 0;
        CCDrawNode* hudDraw = nullptr;
        CCLabelBMFont* hudLabel = nullptr;
    };

    bool init(GJGameLevel* level, bool useReplay, bool dontCreateObjects) {
        if (!PlayLayer::init(level, useReplay, dontCreateObjects)) return false;
        auto winSize = CCDirector::sharedDirector()->getWinSize();

        auto hud = CCNode::create();
        hud->setPosition({12.0f, winSize.height - 90.0f});
        hud->setZOrder(1000);
        this->addChild(hud);

        m_fields->hudDraw = CCDrawNode::create();
        hud->addChild(m_fields->hudDraw);

        m_fields->hudLabel = CCLabelBMFont::create("MaleCNS HUD", "chatFont.fnt");
        m_fields->hudLabel->setAnchorPoint({0.0f, 0.0f});
        m_fields->hudLabel->setPosition({0.0f, 62.0f});
        m_fields->hudLabel->setScale(0.45f);
        hud->addChild(m_fields->hudLabel);
        return true;
    }

    void resetLevel() {
        PlayLayer::resetLevel();
        g_brain.resetState();
        m_fields->isHoldingJump = false;
        m_fields->jumpHoldFrames = 0;
    }

    void update(float dt) {
        PlayLayer::update(dt);
        if (!g_brain.loaded || !m_player1 || m_player1->m_isDead || !m_objects) return;

        constexpr int W = 16, H = 10;
        constexpr float CELL = 30.0f;
        std::vector<float> grid(W * H, 0.0f);
        std::vector<uint8_t> types(W * H, 0);
        CCPoint pPos = m_player1->getPosition();

        for (unsigned int i = 0; i < m_objects->count(); ++i) {
            auto* obj = static_cast<GameObject*>(m_objects->objectAtIndex(i));
            if (!obj) continue;
            float dx = obj->getPosition().x - pPos.x;
            float dy = obj->getPosition().y - pPos.y + (H * CELL * 0.5f);
            if (dx >= 0.0f && dx < W * CELL && dy >= 0.0f && dy < H * CELL) {
                int idx = static_cast<int>(dy / CELL) * W + static_cast<int>(dx / CELL);
                float prox = 1.0f - (dx / (W * CELL)) * 0.4f;
                if (obj->m_objectType == GameObjectType::Hazard) {
                    grid[idx] = std::max(grid[idx], prox);
                    types[idx] = 2;
                } else {
                    grid[idx] = std::max(grid[idx], 0.4f * prox);
                    if (types[idx] != 2) types[idx] = 1;
                }
            }
        }

        if (g_brain.step(grid) >= 1) m_fields->jumpHoldFrames = 3;
        bool jumping = (m_fields->jumpHoldFrames > 0);
        if (jumping) {
            if (!m_fields->isHoldingJump) { this->handleButton(true, 1, true); m_fields->isHoldingJump = true; }
            m_fields->jumpHoldFrames--;
        } else if (m_fields->isHoldingJump) {
            this->handleButton(false, 1, true); m_fields->isHoldingJump = false;
        }

        if (m_fields->hudDraw) {
            m_fields->hudDraw->clear();
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    int idx = y * W + x;
                    float x0 = x * 6.0f, y0 = y * 6.0f;
                    ccColor4F c = {0.1f, 0.1f, 0.15f, 0.6f};
                    if (types[idx] == 2) c = {1.0f, 0.2f, 0.2f, 0.9f};
                    else if (types[idx] == 1) c = {0.2f, 0.8f, 1.0f, 0.8f};
                    CCPoint v[4] = {{x0, y0}, {x0 + 5.0f, y0}, {x0 + 5.0f, y0 + 5.0f}, {x0, y0 + 5.0f}};
                    m_fields->hudDraw->drawPolygon(v, 4, c, 0.0f, {0, 0, 0, 0});
                }
            }
            CCPoint bar[4] = {{0.0f, -8.0f}, {95.0f, -8.0f}, {95.0f, -2.0f}, {0.0f, -2.0f}};
            ccColor4F bCol = jumping ? ccColor4F{0.2f, 1.0f, 0.3f, 1.0f} : ccColor4F{0.2f, 0.2f, 0.2f, 0.8f};
            m_fields->hudDraw->drawPolygon(bar, 4, bCol, 0.0f, {0, 0, 0, 0});
        }
        if (m_fields->hudLabel) {
            auto txt = fmt::format("Spikes: {} | {}", g_brain.lastTotalSpikes, jumping ? "JUMP" : "IDLE");
            m_fields->hudLabel->setString(txt.c_str());
        }
    }
};
