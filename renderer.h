#pragma once
// ─────────────────────────────────────────────────────────────────
//  renderer.h  —  SFML 3.x  |  All UI fixes applied v2
//  Fix 1: Header shows title only (removed name/sir/project text)
//  Fix 2: Status badge has no outline — clean flat look
//  Fix 3: CONTROLS label fully visible (16px gap before buttons)
//  Fix 4: Buttons use mapPixelToCoords — work in fullscreen too
//  Fix 5: Legend placed right after Infection Curve
//  Fix 6: Time/frame reads live from stats every frame
// ─────────────────────────────────────────────────────────────────
#include <SFML/Graphics.hpp>
#include <omp.h>
#include "simulation.h"
#include <sstream>
#include <iomanip>
#include <vector>
#include <string>
#include <functional>

namespace Pal {
    static sf::Color S()      { return {100,149,237}; }
    static sf::Color E()      { return {255,200,  0}; }
    static sf::Color I()      { return {220, 50, 50}; }
    static sf::Color R()      { return { 50,205, 50}; }
    static sf::Color V()      { return {  0,210,210}; }
    static sf::Color BG()     { return { 10, 10, 20}; }
    static sf::Color Panel()  { return { 18, 18, 32}; }
    static sf::Color Card()   { return { 28, 28, 48}; }
    static sf::Color Border() { return { 55, 55, 90}; }
    static sf::Color Accent() { return { 80,130,255}; }
    static sf::Color Txt()    { return {220,220,230}; }
    static sf::Color Dim()    { return {130,130,150}; }
    static sf::Color Green()  { return { 60,200, 80}; }
    static sf::Color Red()    { return {220, 60, 60}; }
    static sf::Color Yellow() { return {240,200,  0}; }
}

struct Button {
    sf::RectangleShape box;
    std::string        label;
    bool               active  = false;
    bool               hovered = false;
    sf::Color          col_on  = Pal::Accent();
    sf::Color          col_off = Pal::Card();

    void setup(float x, float y, float w, float h,
               const std::string& lbl, sf::Color on_col = Pal::Accent()) {
        box.setPosition({x, y});
        box.setSize({w, h});
        box.setOutlineThickness(1.f);
        label  = lbl;
        col_on = on_col;
    }

    // FIX 4: accepts world-space coords (from mapPixelToCoords)
    bool contains(sf::Vector2f world_pt) {
        return box.getGlobalBounds().contains(world_pt);
    }

    void draw(sf::RenderWindow& w, sf::Font& font) {
        // appearance
        if      (active)  { box.setFillColor(col_on);  box.setOutlineColor(col_on);      }
        else if (hovered) { box.setFillColor({50,50,80}); box.setOutlineColor(Pal::Accent()); }
        else              { box.setFillColor(col_off); box.setOutlineColor(Pal::Border()); }
        w.draw(box);
        sf::Text t(font, label, 12);
        auto bs = box.getSize();
        auto bp = box.getPosition();
        auto tb = t.getLocalBounds();
        t.setPosition({
            bp.x + bs.x/2.f - tb.size.x/2.f - tb.position.x,
            bp.y + bs.y/2.f - tb.size.y/2.f - tb.position.y
        });
        t.setFillColor(active ? sf::Color::White : Pal::Txt());
        w.draw(t);
    }
};

class Renderer {
public:
    sf::RenderWindow window;
    sf::Font         font;
    bool             show_heatmap = false;
    Button btn_pause, btn_omp, btn_gpu, btn_heatmap, btn_restart;

    Renderer()
        : window(sf::VideoMode({(unsigned)WIN_W,(unsigned)WIN_H}),
                 "Parallel Epidemic Simulation  |  FA23-BSE-160")
    {
        window.setFramerateLimit(60);
        if (!font.openFromFile("C:/Windows/Fonts/consola.ttf"))
            if (!font.openFromFile("C:/Windows/Fonts/cour.ttf"))
                font.openFromFile("C:/Windows/Fonts/arial.ttf");
        _init_buttons();
    }

    void draw(Simulation& sim) {
        window.clear(Pal::BG());
        _draw_panel_bg();
        if (show_heatmap) _draw_heatmap(sim);
        else              _draw_people(sim);
        _draw_sim_border();
        _draw_panel(sim);
        window.display();
    }

    bool handle_events(Simulation& sim, SimParams& params, bool& restart) {
        // FIX 4: always map through view transform so fullscreen works
        sf::Vector2f mouse = window.mapPixelToCoords(sf::Mouse::getPosition(window));
        btn_pause.hovered   = btn_pause.contains(mouse);
        btn_omp.hovered     = btn_omp.contains(mouse);
        btn_gpu.hovered     = btn_gpu.contains(mouse);
        btn_heatmap.hovered = btn_heatmap.contains(mouse);
        btn_restart.hovered = btn_restart.contains(mouse);

        while (auto ev = window.pollEvent()) {
            if (ev->is<sf::Event::Closed>()) return false;

            if (auto* mb = ev->getIf<sf::Event::MouseButtonPressed>()) {
                if (mb->button == sf::Mouse::Button::Left) {
                    // FIX 4: map pixel click → world coords
                    sf::Vector2f pt = window.mapPixelToCoords(mb->position);
                    _on_click(pt, sim, restart);
                }
            }

            if (auto* kp = ev->getIf<sf::Event::KeyPressed>()) {
                switch (kp->scancode) {
                    case sf::Keyboard::Scan::Space:
                        sim.paused = !sim.paused;
                        btn_pause.active = sim.paused;
                        btn_pause.label  = sim.paused ? "RESUME" : "PAUSE"; break;
                    case sf::Keyboard::Scan::H:
                        show_heatmap = !show_heatmap;
                        btn_heatmap.active = show_heatmap; break;
                    case sf::Keyboard::Scan::O:
                        sim.params.use_openmp = !sim.params.use_openmp;
                        btn_omp.active = sim.params.use_openmp; break;
                    case sf::Keyboard::Scan::G:
                        if (sim.gpu.available) {
                            sim.params.use_opencl = !sim.params.use_opencl;
                            btn_gpu.active = sim.params.use_opencl;
                        } break;
                    case sf::Keyboard::Scan::R:
                        restart=true; sim.paused=false;
                        btn_pause.active=false; btn_pause.label="PAUSE"; break;
                    case sf::Keyboard::Scan::Escape: return false;
                    default: break;
                }
            }
        }
        return true;
    }

private:
    void _init_buttons() {
        // Positions are dummy here; repositioned each frame in _draw_panel
        float bw=82.f, bh=30.f;
        btn_pause.setup  (0,0,bw,   bh,"PAUSE",   {180,140,20});
        btn_omp.setup    (0,0,bw,   bh,"OpenMP",  Pal::Accent());
        btn_gpu.setup    (0,0,bw,   bh,"GPU",     {40,160,100});
        btn_heatmap.setup(0,0,bw,   bh,"HEATMAP", {80,60,160});
        btn_restart.setup(0,0,bw*4+6*3,bh,"RESTART SIMULATION",Pal::Red());
        btn_omp.active = true;
    }

    void _on_click(sf::Vector2f pt, Simulation& sim, bool& restart) {
        if (btn_pause.contains(pt)) {
            sim.paused = !sim.paused;
            btn_pause.active = sim.paused;
            btn_pause.label  = sim.paused ? "RESUME" : "PAUSE";
        }
        if (btn_omp.contains(pt)) {
            sim.params.use_openmp = !sim.params.use_openmp;
            btn_omp.active = sim.params.use_openmp;
        }
        if (btn_gpu.contains(pt) && sim.gpu.available) {
            sim.params.use_opencl = !sim.params.use_opencl;
            btn_gpu.active = sim.params.use_opencl;
        }
        if (btn_heatmap.contains(pt)) {
            show_heatmap = !show_heatmap;
            btn_heatmap.active = show_heatmap;
        }
        if (btn_restart.contains(pt)) {
            restart=true; sim.paused=false;
            btn_pause.active=false; btn_pause.label="PAUSE";
        }
    }

    void _draw_sim_border() {
        sf::RectangleShape b({(float)SIM_W,(float)WIN_H});
        b.setFillColor(sf::Color::Transparent);
        b.setOutlineColor(Pal::Border());
        b.setOutlineThickness(1.f);
        window.draw(b);
    }

    void _draw_people(Simulation& sim) {
        sf::CircleShape dot(3.f);
        dot.setOrigin({3.f,3.f});
        for (auto& p : sim.people) {
            switch (p.state) {
                case State::SUSCEPTIBLE: dot.setFillColor(Pal::S()); break;
                case State::EXPOSED:     dot.setFillColor(Pal::E()); break;
                case State::INFECTED:    dot.setFillColor(Pal::I()); break;
                case State::RECOVERED:   dot.setFillColor(Pal::R()); break;
                case State::VACCINATED:  dot.setFillColor(Pal::V()); break;
            }
            dot.setPosition({p.x,p.y});
            window.draw(dot);
        }
    }

    void _draw_heatmap(Simulation& sim) {
        const int GW=45,GH=32;
        auto grid=sim.get_heatmap(GW,GH);
        float cw=(float)SIM_W/GW, ch=(float)WIN_H/GH;
        sf::RectangleShape cell({cw,ch});
        for (int gy=0;gy<GH;gy++) for (int gx=0;gx<GW;gx++) {
            float v=grid[gy*GW+gx];
            cell.setFillColor(sf::Color((uint8_t)(v*230),(uint8_t)((1.f-v)*40),20,220));
            cell.setPosition({gx*cw,gy*ch});
            window.draw(cell);
        }
    }

    void _draw_panel_bg() {
        sf::RectangleShape panel({(float)UI_W,(float)WIN_H});
        panel.setPosition({(float)SIM_W,0.f});
        panel.setFillColor(Pal::Panel());
        window.draw(panel);
        sf::RectangleShape div({2.f,(float)WIN_H});
        div.setPosition({(float)SIM_W,0.f});
        div.setFillColor(Pal::Accent());
        window.draw(div);
    }

    void _draw_panel(Simulation& sim) {
        float px  = (float)SIM_W + 14.f;
        float py  = 10.f;
        float bw  = 82.f, bh = 30.f, gap = 6.f;
        auto& s   = sim.stats;

        // ── FIX 1: Header — title only ────────────────────────────
        _card(px, py, UI_W-28, 34);
        _txt("EPIDEMIC SIMULATION", px+8, py+8, 14, Pal::Accent());
        py += 42;

        // ── FIX 2: Status badge — flat, no outline ────────────────
        {
            sf::RectangleShape badge({(float)(UI_W-28), 26.f});
            badge.setPosition({px, py});
            badge.setFillColor(sim.paused ? sf::Color(55,38,0) : sf::Color(0,45,18));
            badge.setOutlineThickness(0.f);   // NO outline = no texture look
            window.draw(badge);
            _txt(sim.paused
                     ? "  PAUSED — Space or PAUSE button"
                     : "  RUNNING    Frame: " + std::to_string(sim.frame),
                 px+4, py+6, 11,
                 sim.paused ? Pal::Yellow() : Pal::Green());
            py += 34;
        }

        // ── Population stats ──────────────────────────────────────
        py += 4;
        _txt("POPULATION STATS", px, py, 10, Pal::Dim()); py += 14;
        struct Row { std::string lbl; int val; sf::Color col; };
        for (auto& r : std::vector<Row>{
                {"Susceptible",s.susceptible,Pal::S()},
                {"Exposed",    s.exposed,    Pal::E()},
                {"Infected",   s.infected,   Pal::I()},
                {"Recovered",  s.recovered,  Pal::R()},
                {"Vaccinated", s.vaccinated, Pal::V()}})
        { _stat_row(r.lbl,r.val,s.total,r.col,px,py); py+=20; }
        py += 8;

        // ── Performance ───────────────────────────────────────────
        _card(px, py, UI_W-28, 94);
        _txt("PERFORMANCE", px+8, py+6, 10, Pal::Dim());

        std::string mode_str = sim.params.use_openmp ? "OpenMP" : "Sequential";
        if (sim.params.use_opencl && sim.gpu.available) mode_str += " + GPU";
        _kv("Mode",       mode_str,                               px+8, py+22);

        // FIX 6: always pick the correct timer, read fresh each frame
        {
            double t = sim.params.use_openmp ? s.omp_time : s.seq_time;
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << t << " ms";
            _kv("Time/frame", oss.str(),                          px+8, py+40);
        }
        _kv("CPU Threads", std::to_string(omp_get_max_threads()),px+8, py+58);
        _kv("GPU", sim.gpu.available
                   ? sim.gpu.device_name.substr(0,24) : "Not found",
                                                                  px+8, py+76, 10);
        py += 102;

        // ── Infection curve ───────────────────────────────────────
        _txt("INFECTION CURVE", px, py, 10, Pal::Dim()); py += 12;
        _graph(sim, px, py, (float)(UI_W-28), 95.f);
        py += 103;

        // ── FIX 5: Legend immediately after graph ─────────────────
        _txt("LEGEND", px, py, 10, Pal::Dim()); py += 12;
        struct LG { const char* n; sf::Color c; };
        std::vector<LG> lgs = {
            {"Susceptible",Pal::S()},{"Exposed",  Pal::E()},
            {"Infected",   Pal::I()},{"Recovered",Pal::R()},
            {"Vaccinated", Pal::V()}
        };
        // Two-column layout to save vertical space
        for (int i=0;i<(int)lgs.size();i++) {
            float lx = (i%2==0) ? px : px+(UI_W-28)/2.f;
            float ly = py + (i/2)*16.f;
            sf::CircleShape dot(4.f);
            dot.setFillColor(lgs[i].c);
            dot.setPosition({lx,ly+1.f});
            window.draw(dot);
            _txt(lgs[i].n, lx+14, ly, 10, Pal::Txt());
        }
        py += ((int)(lgs.size()+1)/2)*16 + 10;

        // ── FIX 3: CONTROLS label fully visible ───────────────────
        _txt("CONTROLS", px, py, 10, Pal::Dim());
        py += 16;   // 16px gap so title never overlaps buttons

        // Reposition all buttons to current py
        btn_pause.box.setPosition  ({px,             py});
        btn_omp.box.setPosition    ({px+bw+gap,      py});
        btn_gpu.box.setPosition    ({px+2*(bw+gap),  py});
        btn_heatmap.box.setPosition({px+3*(bw+gap),  py});
        btn_restart.box.setPosition({px,         py+bh+gap});

        btn_pause.draw(window,font);
        btn_omp.draw(window,font);
        btn_gpu.draw(window,font);
        btn_heatmap.draw(window,font);
        btn_restart.draw(window,font);

        // Grey overlay if GPU unavailable
        if (!sim.gpu.available) {
            sf::RectangleShape ov(btn_gpu.box.getSize());
            ov.setPosition(btn_gpu.box.getPosition());
            ov.setFillColor({0,0,0,150});
            window.draw(ov);
            auto gp=btn_gpu.box.getPosition();
            auto gs=btn_gpu.box.getSize();
            _txt("N/A",gp.x+gs.x/2.f-10.f,gp.y+9.f,10,{90,90,90});
        }

        py += bh+gap+bh+10;
        _txt("Space=Pause  H=Heat  O=OMP  R=Reset  Esc=Quit",
             px, py, 9, Pal::Dim());
    }

    void _graph(Simulation& sim, float px, float py, float gw, float gh) {
        _card(px,py,gw,gh);
        int n=(int)sim.hist_S.size(), total=sim.stats.total;
        if (n<2||total==0) return;
        auto line=[&](std::vector<int>& h,sf::Color c){
            sf::VertexArray va(sf::PrimitiveType::LineStrip,n);
            for (int i=0;i<n;i++){
                va[i].position={px+(float)i/(n-1)*gw,py+gh-(float)h[i]/total*gh};
                va[i].color=c;
            }
            window.draw(va);
        };
        line(sim.hist_S,Pal::S()); line(sim.hist_E,Pal::E());
        line(sim.hist_I,Pal::I()); line(sim.hist_R,Pal::R());
    }

    void _card(float x,float y,float w,float h){
        sf::RectangleShape r({w,h});
        r.setPosition({x,y}); r.setFillColor(Pal::Card());
        r.setOutlineColor(Pal::Border()); r.setOutlineThickness(1.f);
        window.draw(r);
    }

    void _txt(const std::string& s,float x,float y,int sz=12,sf::Color c={220,220,230}){
        sf::Text t(font,s,(unsigned)sz);
        t.setPosition({x,y}); t.setFillColor(c);
        window.draw(t);
    }

    void _kv(const std::string& k,const std::string& v,float x,float y,int sz=11){
        _txt(k+":",x,y,sz,Pal::Dim());
        _txt(v,x+100,y,sz,Pal::Txt());
    }

    void _stat_row(const std::string& lbl,int val,int total,
                   sf::Color col,float x,float y)
    {
        sf::CircleShape pip(4.f);
        pip.setFillColor(col); pip.setPosition({x,y+2.f});
        window.draw(pip);
        _txt(lbl,x+14,y,11,Pal::Txt());
        float bx=x+100, bw=(float)(UI_W-28-110);
        float fill=total>0?(float)val/total*bw:0.f;
        sf::RectangleShape bg({bw,8.f}); bg.setPosition({bx,y+3.f});
        bg.setFillColor({35,35,60}); window.draw(bg);
        if (fill>0.f){
            sf::RectangleShape bar({fill,8.f}); bar.setPosition({bx,y+3.f});
            bar.setFillColor(col); window.draw(bar);
        }
        _txt(std::to_string(val),bx+bw+4,y,10,col);
    }
};