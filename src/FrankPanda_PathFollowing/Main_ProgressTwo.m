%% Main_ProgressTwo.m
% panda_rl_starter_code

% Reuse the settings and robot from the starter.
% cfg.robot = robot;
% cfg.eeName = eeName;
% cfg.q0 = qReady(:);
% cfg.fingers = [gripperOpening gripperOpening];
% 
% armBodies = robot.Bodies(cellfun( ...
%     @(b) strcmp(b.Joint.Type,'revolute'), robot.Bodies));
% assert(numel(armBodies) == 7)
% 
% limits = cellfun(@(b) b.Joint.PositionLimits, armBodies, ...
%     'UniformOutput', false);
% limits = vertcat(limits{:});
% cfg.qMin = limits(:,1);
% cfg.qMax = limits(:,2);

% Proposed values for initial testing. These are not starter settings.
% cfg.radiusRange = [0.045 0.060];   % m
% cfg.centerAngleRange = [-0.2 0.2]; % rad from the positive X direction
% cfg.direction = 1;                % counterclockwise
% cfg.progressCap = 0.15;           % rad of rewarded progress per step
% cfg.jointMargin = 0.10;           % rad inside the mechanical limits
% cfg.sigmaSafe = 0.05;             % translational Jacobian threshold
% 
% % Order: radial, vertical, progress, smoothness, joint margin, singularity.
% cfg.weights = [1000 1000 5 1 5 5];
% cfg.rewardThreshold = -10;
% cfg.failurePenalty = 50;
% 
% % Separate the development circle generator from the held-out eval seed.
% circleStream = RandStream('mt19937ar','Seed',cfg.trainSeed);
% 
% obsInfo = rlNumericSpec([28 1]);
% obsInfo.Name = 'Panda path observations';
% 
% actInfo = rlNumericSpec([7 1], ...
%     'LowerLimit', -cfg.maxIncrement*ones(7,1), ...
%     'UpperLimit',  cfg.maxIncrement*ones(7,1));
% actInfo.Name = 'Arm joint increments';
% 
% h = helper_functions();
% 
% resetFcn = @() h.reset(cfg,circleStream);
% stepFcn  = @(action,info) h.step(action,info,cfg);
% 
% env = rlFunctionEnv(obsInfo,actInfo,stepFcn,resetFcn);
% 
% reset(env);
% h.draw(cfg,env.Info);
%% Verify reset and one environment step
obs0 = reset(env);
s0 = env.Info;
h.draw(cfg,s0);

% Zero joint increments should hold the pose for one simulation step.
[obs1,reward,isDone] = step(env,zeros(7,1));
s1 = env.Info;

assert(isequal(size(obs0),[28 1]) && isequal(size(obs1),[28 1]))
assert(s0.stepCount == 0 && s1.stepCount == 1)
assert(isequal(s1.q,s0.q) && isequal(s1.p,s0.p))
assert(isequal(s1.center,s0.center) && s1.radius == s0.radius)
assert(s1.progress == s0.progress && isfinite(reward) && ~isDone)

fprintf('step %d -> %d | reward %.4f | IsDone %d\n', ...
    s0.stepCount,s1.stepCount,reward,isDone);
%% Validate resets, clipping and two specific failure conditions
rows=zeros(20,17);
for k=1:20
    o=reset(env); s=env.Info;
    extent=[s.radius;s.radius;0];
    assert(isequal(size(o),[28 1]) && all(isfinite(o)))
    assert(all(s.q>=cfg.qMin & s.q<=cfg.qMax) && ~h.checkCollision(cfg,s.q))
    assert(all(s.p>=cfg.box(:,1) & s.p<=cfg.box(:,2)))
    assert(all(s.center-extent>=cfg.box(:,1) & s.center+extent<=cfg.box(:,2)))
    assert(s.progress==0 && s.stepCount==0 && s.reason=="running")
    rows(k,:)=[k s.q.' s.p.' s.center.' s.radius s.pathError 1];
    fprintf('Reset %d/20 passed\n',k)
end
names=["Reset","q"+string(1:7),"HandX","HandY","HandZ","CenterX","CenterY","CenterZ","Radius","StartError","CollisionFree"];
% %writetable(array2table(rows,'VariableNames',cellstr(names)),fullfile(out,'Resets.csv'))
start=s;
neutral=poseState(cfg,start,cfg.q0);
assert(~h.checkCollision(cfg,neutral.q))
clips=zeros(14,4); row=0;
for j=1:7
    for direction=[-1 1]
        expected=zeros(7,1); expected(j)=direction*cfg.maxIncrement;
        [~,~,done,next]=h.step(5*expected,neutral,cfg);
        assert(~done && norm(next.clippedAction-expected,inf)<1e-12)
        assert(norm(next.q-neutral.q-expected,inf)<1e-12)
        row=row+1;
        clips(row,:)=[j 5*expected(j) next.clippedAction(j) next.q(j)-neutral.q(j)];
        fprintf('Joint %d | requested %+.3f rad | clipped %+.3f rad | applied %+.3f rad\n', ...
    j, 5*expected(j), next.clippedAction(j), next.q(j)-neutral.q(j));
    end
end
% %writetable(array2table(clips,'VariableNames',{'Joint','Requested','Clipped','Applied'}),fullfile(out,'Clipping.csv'))
% 
% %Isolate a single joint-limit crossing using an initially legal pose.
q=cfg.q0; q(1)=cfg.qMax(1)-cfg.maxIncrement/2;
limitStart=poseState(cfg,start,q);
assert(~h.checkCollision(cfg,q))
a=zeros(7,1); a(1)=cfg.maxIncrement;
limitTest=expectFailure(h,cfg,limitStart,a,"joint limit");
% 
% %Find a real colliding pose, then bracket the collision boundary.
probe=RandStream('mt19937ar','Seed',31415);
safe=cfg.q0; found=false;
for n=1:3000
    hit=cfg.qMin+rand(probe,7,1).*(cfg.qMax-cfg.qMin);
    if h.checkCollision(cfg,hit)
        found=true;
        break
    end
end
assert(found,'No collision found within search budget.')
while norm(hit-safe,inf)>0.8*cfg.maxIncrement
    mid=(hit+safe)/2;
    if h.checkCollision(cfg,mid)
        hit=mid;
    else
        safe=mid;
    end
end
a=hit-safe;
assert(~h.checkCollision(cfg,safe) && h.checkCollision(cfg,safe+a))
collisionTest=expectFailure(h,cfg,poseState(cfg,start,safe),a,"self collision");
disp([limitTest; collisionTest])
% %writetable([limitTest;collisionTest],fullfile(out,'Termination.csv'))
%% Prescribed action sequences and plots
start = s0;
q = cfg.q0;
q(1) = cfg.qMax(1) - cfg.maxIncrement/2;
limitStart = poseState(cfg,start,q);
assert(~h.checkCollision(cfg,limitStart.q))
[passed,commands]=h.reference(cfg,start);
assert(passed,'Reference did not reproduce the accepted case.')
lap = replay(h,cfg,start,commands,true,"Reference lap");
assert(lap.Reason(end)=="success")
stationary = replay(h,cfg,start,zeros(7,cfg.maxSteps), ...
    true,"Hold still");
assert(stationary.Reason(end)=="timeout" && all(stationary.Progress==0))
commands=zeros(7,5); commands(1,end)=cfg.maxIncrement;
failure = replay(h,cfg,limitStart,commands, ...
    true,"Hold then cross joint limit");
assert(failure.Reason(end)=="joint limit" && height(failure)==5)
logs={lap,stationary,failure};
titles=["Reference lap","Hold still","Hold then cross joint limit"];
fig=figure('Name','Action sequence evidence');
tiledlayout(3,2)
for k=1:3
    L=logs{k};
    nexttile; plot(L.Step,L.Reward); grid on
    title(titles(k)); xlabel('Step'); ylabel('Reward')
    nexttile; stairs([0;L.Step],[0;double(L.Done)]); ylim([-0.1 1.1]); grid on
    title(L.Reason(end)); xlabel('Step'); ylabel('IsDone')
    % writetable(L,fullfile(out,sprintf('Sequence%d.csv',k)))
end
% exportgraphics(fig,fullfile(out,'Reward_and_Termination.png'))
%% Random-policy baseline over 30 held-out cases
evalSeed=cfg.evalSeed; actionSeed=7;
casesStream=RandStream('mt19937ar','Seed',evalSeed);
actionsStream=RandStream('mt19937ar','Seed',actionSeed);
N=cfg.numEvalCases; assert(N==30)
initialStates=cell(N,1); returns=zeros(N,1); steps=zeros(N,1); reasons=strings(N,1);
for k=1:N
    [~,s]=h.reset(cfg,casesStream);
    initialStates{k}=s;
    for t=1:cfg.maxSteps
        a=(2*rand(actionsStream,7,1)-1)*cfg.maxIncrement;
        [~,r,done,s]=h.step(a,s,cfg);
        returns(k)=returns(k)+r;
        if done, break; end
    end
    assert(done)
    steps(k)=t; reasons(k)=s.reason;
    fprintf('Case %d/%d: %s, return %.3f\n',k,N,s.reason,returns(k))
end
success=reasons=="success";
baseline=table((1:N)',steps,reasons,success,returns,'VariableNames', ...
    {'Case','Steps','Termination','Success','Return'});
% writetable(baseline,fullfile(out,'RandomBaseline.csv'))
%save(fullfile(out,'HeldOutCases.mat'),'initialStates','evalSeed','actionSeed')
summary=table(sum(success),N,100*mean(success),mean(returns),std(returns), ...
    'VariableNames',{'Successes','Cases','SuccessPercent','MeanReturn','StdReturn'});
disp(summary)
% writetable(summary,fullfile(out,'RandomSummary.csv'))
%% other helper functions
function s=poseState(c,s,q)
    s.q=q;
    T=getTransform(c.robot,[q.' c.fingers],c.eeName);
    s.p=T(1:3,4); offset=s.p-s.center;
    s.phase=atan2(offset(2),offset(1));
    s.pathError=hypot(hypot(offset(1),offset(2))-s.radius,offset(3));
    s.tracking=s.pathError<=c.posTol;
    s.maxPathError=double(s.tracking)*s.pathError;
    s.progress=0; s.stepCount=0; s.reason="running";
    s.qdot=zeros(7,1); s.handVelocity=zeros(3,1); s.lastAction=zeros(7,1);
    s.rewardTerms=zeros(7,1);
end

function result=expectFailure(h,c,s,a,expected)
    [~,r,done,next]=h.step(a,s,c);
    assert(done && next.reason==expected && r==-c.failurePenalty)
    assert(isequal(next.q,s.q))
    result=table(expected,next.reason,done,r,'VariableNames',{'Expected','Observed','Done','Reward'});
end

function L = replay(h,c,s,A,animate,sequenceName)
    if nargin < 5
        animate = false;
    end
    if nargin < 6
        sequenceName = "Motion sequence";
    end

    n = size(A,2);
    reward = zeros(n,1);
    done = false(n,1);
    progress = zeros(n,1);
    pathError = zeros(n,1);
    reason = strings(n,1);

    if animate
        ax = h.draw(c,s);
        title(ax,sequenceName + " | Initial state");
        drawnow;
        pause(c.dt);
    end

    for k = 1:n
        frameTimer = tic;

        [~,reward(k),done(k),s] = h.step(A(:,k),s,c);
        progress(k) = s.progress;
        pathError(k) = s.pathError;
        reason(k) = s.reason;

        % Closing the animation window lets the computation continue.
        if animate && isgraphics(ax)
            h.draw(c,s,ax);
            title(ax,sprintf( ...
                '%s | Step %d | Reward %.3f | %s', ...
                char(sequenceName),k,reward(k),char(s.reason)));
            drawnow;
            pause(max(0,c.dt-toc(frameTimer)));
        end

        if done(k)
            break
        end
    end

    idx = (1:k)';
    L = table(idx,reward(idx),done(idx),progress(idx), ...
        pathError(idx),reason(idx), ...
        'VariableNames', ...
        {'Step','Reward','Done','Progress','PathError','Reason'});

    L = [L,array2table(A(:,idx).', ...
        'VariableNames',cellstr("dq"+string(1:7)))];
end