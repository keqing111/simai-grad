"""Isolated training notification and prediction hooks for the 8-rank scenario."""
from .lab import ROOT
from .protect_build import replace_once, build_variant
from .shared_next_holdout import clock

RAW = ROOT/'runs/gap_prediction'
DEST = RAW/'build'
EXE = DEST/'SimAIGapPrediction'


def controller(routing,replay):
    routing,replay = clock(routing,replay)
    routing = replace_once(routing,'std::string guard;', '''std::string guard;
    Ns since[2]={-1,-1};
    std::vector<Ns> seen_gap[2];
    std::ofstream notices;
    void resumed(int job) {
        if (job<0 || job>=2 || since[job]<0) return;
        auto& recent=seen_gap[job];
        recent.push_back(now()-since[job]);
        if (recent.size()>4) recent.erase(recent.begin());
        until.at(job)=0;
        since[job]=-1;
    }''')
    routing = replace_once(routing,'until.assign(spines, -1);',
        'until.assign(spines, -1); notices.open("notices.csv");')
    routing = replace_once(routing,'''    Ns gap=flows.at(next->ids.at(0)).gap;
    until.at(job)=gap>0?now()+gap:0;''','''    const auto& f=flows.at(next->ids.at(0));
    if(f.step%6!=0) {until.at(job)=0; return;}
    check(job>=0 && job<2 && since[job]<0,"invalid phase");
    Ns budget=150000;
    if(guard=="fit") budget=f.gap; // only the declared-time oracle
    if(guard=="history" && !seen_gap[job].empty())
        budget=*std::min_element(seen_gap[job].begin(),seen_gap[job].end());
    if(guard=="idle") budget=1000000000;
    if(guard=="static" || guard=="pin") budget=0;
    since[job]=now();
    until.at(job)=now()+budget;
    notices<<job<<','<<f.step<<','<<now()<<','<<budget<<'\\n';''')
    routing = replace_once(routing,'guard=="clock","invalid guard"',
        'guard=="clock" || guard=="history" || guard=="nominal","invalid guard"')
    routing = replace_once(routing,'guard=="fit" && cost.finish+5000',
        '(guard=="fit" || guard=="history" || guard=="nominal") && cost.finish+5000')
    replay = replace_once(replay,'        f.ready=now();','        f.ready=now(); resumed(f.job);')
    replay = replace_once(replay,'        out.close();','        out.close(); notices.close();')
    return routing,replay


if __name__=='__main__':
    build_variant(DEST,EXE,controller,'gap_prediction')
