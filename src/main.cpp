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
    int lastSpikes = 0;
    float gain = 25.0f;
    std::vector<uint32_t> rowPtr, colIdx, inIds, motIds;
    std::vector<float> weights, vMem;
    std::vector<uint8_t> spikes;

    bool load(const auto& path) {
        auto res = geode::utils::file::readBinary(path);
        if (!res) return false;
        const auto& b = res.unwrap();
        if (b.size() < 16) return false;

        size_t off = 0;
        auto rd = [&](auto& d) { std::memcpy(&d, b.data() + off, sizeof(d)); off += sizeof(d); };
        uint32_t nIn = 0, nMot = 0;
        rd(numNeurons); rd(numSynapses); rd(nIn); rd(nMot);
        if (b.size() < off + (numNeurons + 1) * 4 + numSynapses * 8 + (nIn + nMot) * 4) return false;

        rowPtr.resize(numNeurons + 1); colIdx.resize(numSynapses); weights.resize(numSynapses);
        inIds.resize(nIn); motIds.resize(nMot);
        auto rv = [&](auto& v) { size_t n = v.size() * sizeof(v[0]); std::memcpy(v.data(), b.data() + off, n); off += n; };
        rv(rowPtr); rv(colIdx); rv(weights); rv(inIds); rv(motIds);

        reset();
        loaded = true;
        return true;
    }

    void reset() {
        vMem.assign(numNeurons, -52.0f);
        spikes.assign(numNeurons, 0);
        lastSpikes = 0;
    }

    int step(const std::vector<float>& grid) {
        if (!loaded) return 0;
        std::vector<float> nV(numNeurons, -52.0f);
        std::vector<uint8_t> nS(numNeurons, 0);
        float decay = std::exp(-1.0f / 20.0f);

        for (uint32_t i = 0; i < numNeurons; ++i) {
            float cur = 0.0f;
            for (uint32_t j = rowPtr[i]; j < rowPtr[i + 1]; ++j)
                if (spikes[colIdx[j]]) cur += weights[j];
            nV[i] = -52.0f + (vMem[i] + 52.0f) * decay + cur;
        }

        for (size_t i = 0; i < std::min(grid.size(), inIds.size()); ++i)
            if (inIds[i] < numNeurons && grid[i] > 0.0f) nV[inIds[i]] += grid[i] * gain;

        int tot = 0;
        for (uint32_t i = 0; i < numNeurons; ++i) {
            if (nV[i] >= -45.0f) { nS[i] = 1; nV[i] = -52.0f; tot++; }
        }
        vMem = std::move(nV); spikes = std::move(nS); lastSpikes = tot;

        int mot = 0;
        for (uint32_t m : motIds) if (m < numNeurons && spikes[m]) mot++;
        return mot;
    }
};

static ConnectomeBrain g_brain;

$on_mod(Loaded) {
    bool ok = g_brain.load(Mod::get()->getResourcesDir() / "connectome.bin");
    log::info("MaleCNS connectome loaded: {} ({} neurons)", ok, g_brain.numNeurons);
}

static void drawBox(CCDrawNode* draw, float x0, float y0, float x1, float y1, ccColor4F fill) {
    CCPoint pts[4] = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
    draw->drawPolygon(pts, 4, fill, 0.5f, fill);
}

class $modify(BrainPlayLayer, PlayLayer) {
    struct Fields {
        bool holding = false, wasDead = false;
        int holdFrames = 0;
        float score = 0.0f, flash = 0.0f, lastX = 0.0f;
        CCDrawNode* draw = nullptr;
        CCLabelBMFont* jumpLbl = nullptr;
        CCLabelBMFont* rewLbl = nullptr;
    };

    bool init(GJGameLevel* level, bool dontCreateObjects) {
        if (!PlayLayer::init(level, dontCreateObjects)) return false;
        auto win = CCDirector::get()->getWinSize();

        auto hud = CCNode::create();
        hud->setPosition({15.0f, win.height - 115.0f});
        hud->setZOrder(9999);
        this->addChild(hud);

        m_fields->draw = CCDrawNode::create();
        hud->addChild(m_fields->draw);

        m_fields->jumpLbl = CCLabelBMFont::create("JUMP: NO", "chatFont.fnt");
        m_fields->jumpLbl->setAnchorPoint({0.0f, 0.0f});
        m_fields->jumpLbl->setPosition({0.0f, 82.0f});
        m_fields->jumpLbl->setScale(0.55f);
        hud->addChild(m_fields->jumpLbl);

        m_fields->rewLbl = CCLabelBMFont::create("Score: 0", "chatFont.fnt");
        m_fields->rewLbl->setAnchorPoint({0.0f, 0.0f});
        m_fields->rewLbl->setPosition({0.0f, 68.0f});
        m_fields->rewLbl->setScale(0.50f);
        hud->addChild(m_fields->rewLbl);
        return true;
    }

    void resetLevel() {
        PlayLayer::resetLevel();
        g_brain.reset();
        m_fields->holding = false; m_fields->wasDead = false; m_fields->holdFrames = 0;
        m_fields->score = 0.0f; m_fields->flash = 0.0f;
        m_fields->lastX = m_player1 ? m_player1->getPosition().x : 0.0f;
    }

    void update(float dt) {
        PlayLayer::update(dt);
        if (!m_player1 || !m_objects) return;

        if (!g_brain.loaded) {
            if (m_fields->jumpLbl) m_fields->jumpLbl->setString("ERROR: connectome.bin missing!");
            return;
        }

        if (m_player1->m_isDead) {
            if (!m_fields->wasDead) {
                m_fields->wasDead = true;
                m_fields->score -= 100.0f;
                m_fields->flash = -1.0f;
                g_brain.gain = std::clamp(g_brain.gain + 1.5f, 15.0f, 45.0f);
            }
            if (m_fields->jumpLbl) m_fields->jumpLbl->setString("JUMP: CRASHED");
            if (m_fields->rewLbl) {
                auto s = fmt::format("Score: {:.0f} (-100 PUNISH)", m_fields->score);
                m_fields->rewLbl->setString(s.c_str());
            }
            if (m_fields->draw) {
                drawBox(m_fields->draw, 0.0f, -18.0f, 110.0f, -11.0f, {1.0f, 0.15f, 0.15f, 1.0f});
            }
            return;
        }

        constexpr int W = 16, H = 10;
        std::vector<float> grid(W * H, 0.0f);
        std::vector<uint8_t> types(W * H, 0);
        CCPoint p = m_player1->getPosition();

        m_fields->score += std::max(0.0f, p.x - m_fields->lastX) * 0.05f;
        m_fields->lastX = p.x;

        bool cleared = false;
        for (unsigned int i = 0; i < m_objects->count(); ++i) {
            auto* o = static_cast<GameObject*>(m_objects->objectAtIndex(i));
            if (!o) continue;
            float dx = o->getPosition().x - p.x, dy = o->getPosition().y - p.y + 150.0f;
            if (o->m_objectType == GameObjectType::Hazard && dx < -15.0f && dx > -45.0f) cleared = true;
            if (dx >= 0.0f && dx < 480.0f && dy >= 0.0f && dy < 300.0f) {
                int idx = static_cast<int>(dy / 30.0f) * W + static_cast<int>(dx / 30.0f);
                float prox = 1.0f - (dx / 480.0f) * 0.4f;
                if (o->m_objectType == GameObjectType::Hazard) { grid[idx] = std::max(grid[idx], prox); types[idx] = 2; }
                else { grid[idx] = std::max(grid[idx], 0.4f * prox); if (types[idx] != 2) types[idx] = 1; }
            }
        }

        if (cleared && m_fields->flash <= 0.1f) { m_fields->score += 25.0f; m_fields->flash = 1.0f; }
        if (m_fields->flash > 0.0f) m_fields->flash = std::max(0.0f, m_fields->flash - dt * 2.0f);
        if (m_fields->flash < 0.0f) m_fields->flash = std::min(0.0f, m_fields->flash + dt * 2.0f);

        if (g_brain.step(grid) >= 1) m_fields->holdFrames = 3;
        bool jmp = (m_fields->holdFrames > 0);
        if (jmp) {
            if (!m_fields->holding) { this->handleButton(true, 1, true); m_fields->holding = true; }
            m_fields->holdFrames--;
        } else if (m_fields->holding) {
            this->handleButton(false, 1, true); m_fields->holding = false;
        }

        if (m_fields->draw) {
            m_fields->draw->clear();
            drawBox(m_fields->draw, -4.0f, -22.0f, 116.0f, 68.0f, {0.05f, 0.06f, 0.1f, 0.75f});

            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    int idx = y * W + x;
                    ccColor4F c = {0.18f, 0.2f, 0.26f, 0.8f};
                    if (types[idx] == 2) c = {1.0f, 0.2f, 0.2f, 1.0f};
                    else if (types[idx] == 1) c = {0.2f, 0.85f, 1.0f, 0.9f};
                    drawBox(m_fields->draw, x * 7.0f, y * 6.5f, x * 7.0f + 5.5f, y * 6.5f + 5.0f, c);
                }
            }
            ccColor4F jc = jmp ? ccColor4F{0.2f, 1.0f, 0.3f, 1.0f} : ccColor4F{0.25f, 0.25f, 0.3f, 0.9f};
            drawBox(m_fields->draw, 0.0f, -9.0f, 110.0f, -3.0f, jc);

            ccColor4F rc = m_fields->flash > 0.0f ? ccColor4F{0.2f, 1.0f, 0.4f, 1.0f} : ccColor4F{0.2f, 0.6f, 1.0f, 0.95f};
            float w = std::clamp(m_fields->score / 200.0f, 0.08f, 1.0f) * 110.0f;
            drawBox(m_fields->draw, 0.0f, -18.0f, w, -11.0f, rc);
        }

        if (m_fields->jumpLbl) {
            auto jt = fmt::format("JUMP: {} | Spikes: {}", jmp ? "YES!" : "NO", g_brain.lastSpikes);
            m_fields->jumpLbl->setString(jt.c_str());
        }
        if (m_fields->rewLbl) {
            auto rt = fmt::format("Score: {:+.0f}{}", m_fields->score, m_fields->flash > 0.2f ? " (+25 REWARD)" : "");
            m_fields->rewLbl->setString(rt.c_str());
        }
    }
};
