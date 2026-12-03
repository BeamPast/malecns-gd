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
    g_brain.load(Mod::get()->getResourcesDir() / "connectome.bin");
}

class $modify(BrainPlayLayer, PlayLayer) {
    struct Fields {
        bool holding = false, wasDead = false;
        int holdFrames = 0;
        float score = 0.0f, flash = 0.0f, lastX = 0.0f;
        std::vector<CCLayerColor*> cells;
        CCLayerColor* jumpBar = nullptr;
        CCLayerColor* rewBar = nullptr;
        CCLabelBMFont* jumpLbl = nullptr;
        CCLabelBMFont* rewLbl = nullptr;
    };

    bool init(GJGameLevel* level, bool dontCreateObjects) {
        if (!PlayLayer::init(level, dontCreateObjects)) return false;
        auto win = CCDirector::get()->getWinSize();

        auto hud = CCNode::create();
        hud->setPosition({15.0f, win.height - 135.0f});
        hud->setZOrder(9999);
        this->addChild(hud);

        auto bg = CCLayerColor::create({10, 12, 20, 190}, 122.0f, 102.0f);
        bg->setPosition({-5.0f, -22.0f});
        hud->addChild(bg);

        m_fields->cells.resize(160, nullptr);
        for (int y = 0; y < 10; ++y) {
            for (int x = 0; x < 16; ++x) {
                auto cell = CCLayerColor::create({35, 42, 58, 210}, 6.0f, 5.5f);
                cell->setPosition({x * 7.0f, y * 6.5f});
                hud->addChild(cell);
                m_fields->cells[y * 16 + x] = cell;
            }
        }

        m_fields->jumpBar = CCLayerColor::create({60, 65, 75, 230}, 111.0f, 5.0f);
        m_fields->jumpBar->setPosition({0.0f, -8.0f});
        hud->addChild(m_fields->jumpBar);

        m_fields->rewBar = CCLayerColor::create({50, 150, 255, 240}, 111.0f, 5.0f);
        m_fields->rewBar->setPosition({0.0f, -16.0f});
        hud->addChild(m_fields->rewBar);

        m_fields->jumpLbl = CCLabelBMFont::create("JUMP: NO", "chatFont.fnt");
        m_fields->jumpLbl->setAnchorPoint({0.0f, 0.0f});
        m_fields->jumpLbl->setPosition({0.0f, 80.0f});
        m_fields->jumpLbl->setScale(0.45f);
        hud->addChild(m_fields->jumpLbl);

        m_fields->rewLbl = CCLabelBMFont::create("Score: 0", "chatFont.fnt");
        m_fields->rewLbl->setAnchorPoint({0.0f, 0.0f});
        m_fields->rewLbl->setPosition({0.0f, 67.0f});
        m_fields->rewLbl->setScale(0.45f);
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

    void postUpdate(float dt) {
        PlayLayer::postUpdate(dt);
        if (!m_player1) return;

        if (!g_brain.loaded) {
            if (m_fields->jumpLbl) m_fields->jumpLbl->setString("ERR: No connectome.bin");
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
                auto s = fmt::format("Score: {:.0f} (-100)", m_fields->score);
                m_fields->rewLbl->setString(s.c_str());
            }
            if (m_fields->rewBar) m_fields->rewBar->setColor({255, 45, 45});
            return;
        }

        constexpr int W = 16, H = 10;
        std::vector<float> grid(W * H, 0.0f);
        std::vector<uint8_t> types(W * H, 0);
        CCPoint p = m_player1->getPosition();

        m_fields->score += std::max(0.0f, p.x - m_fields->lastX) * 0.05f;
        m_fields->lastX = p.x;

               bool cleared = false;
        int seenCount = 0;

        if (m_objects) {
            for (auto* o : CCArrayExt<GameObject*>(m_objects)) {
                if (!o || o->m_isDecoration) continue;
                CCPoint oPos = o->getPosition();
                if (oPos.x == 0.0f && oPos.y == 0.0f) oPos = o->getRealPosition();

                float dx = oPos.x - p.x;
                if (dx < -45.0f || dx >= 480.0f) continue;

                float dy = oPos.y - p.y + 150.0f;
                auto t = o->getType();
                bool isHaz = (t == GameObjectType::Hazard || o->m_objectType == GameObjectType::Hazard);

                if (isHaz && dx < -15.0f) cleared = true;

                if (dx >= -15.0f && dy >= 0.0f && dy < 300.0f) {
                    int gx = std::clamp(static_cast<int>((dx + 15.0f) / 30.0f), 0, W - 1);
                    int gy = std::clamp(static_cast<int>(dy / 30.0f), 0, H - 1);
                    int idx = gy * W + gx;
                    float prox = 1.0f - std::clamp(dx / 480.0f, 0.0f, 1.0f) * 0.4f;

                    if (isHaz) {
                        grid[idx] = std::max(grid[idx], prox);
                        types[idx] = 2;
                        seenCount++;
                    } else {
                        grid[idx] = std::max(grid[idx], 0.4f * prox);
                        if (types[idx] != 2) types[idx] = 1;
                        seenCount++;
                    }
                }
            }
        }


               for (auto* o : m_activeObjects) {
            scanObj(o);
        }
        if (seenCount == 0 && m_objects) {
            for (auto* o : CCArrayExt<GameObject*>(m_objects)) scanObj(o);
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

        if (m_fields->cells.size() == 160) {
            for (int i = 0; i < 160; ++i) {
                if (!m_fields->cells[i]) continue;
                if (types[i] == 2) m_fields->cells[i]->setColor({255, 50, 55});
                else if (types[i] == 1) m_fields->cells[i]->setColor({50, 215, 255});
                else m_fields->cells[i]->setColor({35, 42, 58});
            }
        }

        if (m_fields->jumpBar) {
            m_fields->jumpBar->setColor(jmp ? ccColor3B{50, 255, 90} : ccColor3B{60, 65, 75});
        }
        if (m_fields->rewBar) {
            m_fields->rewBar->setColor(m_fields->flash > 0.0f ? ccColor3B{50, 255, 110} : ccColor3B{50, 150, 255});
            float scaleX = std::clamp(m_fields->score / 200.0f, 0.08f, 1.0f);
            m_fields->rewBar->setScaleX(scaleX);
        }

        if (m_fields->jumpLbl) {
            auto jt = fmt::format("JUMP:{} | Obj:{} | Spk:{}", jmp ? "YES" : "NO", seenCount, g_brain.lastSpikes);
            m_fields->jumpLbl->setString(jt.c_str());
        }
        if (m_fields->rewLbl) {
            auto rt = fmt::format("Score: {:+.0f}{}", m_fields->score, m_fields->flash > 0.2f ? " (+25)" : "");
            m_fields->rewLbl->setString(rt.c_str());
        }
    }
};
